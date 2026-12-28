//! Equirectangular linear HDR [`EnvironmentMap`]s, scene [`EnvironmentConfig`] descriptors,
//! zero-dependency Radiance `.hdr` (`RGBE`) parsing and encoding ([`parse_hdr`], [`write_hdr`],
//! [`load_hdr_from_path`]), and deterministic procedural studio/sky HDR presets.

use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use glam::Vec3;

use crate::assets::AssetError;
use crate::math::{fract, hash, smoothstep};

static NEXT_ENV_CONTENT_ID: AtomicU64 = AtomicU64::new(1);

/// Maximum pixel count accepted by [`parse_hdr`] (`64` megapixels) to reject corrupt dimensions.
const MAX_HDR_PIXELS: usize = 64 * 1024 * 1024;

/// Maximum ASCII header lines permitted before the blank line in a Radiance `.hdr` stream.
const MAX_HDR_HEADER_LINES: usize = 256;

#[inline]
fn next_env_content_id() -> u64 {
    NEXT_ENV_CONTENT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Converts a world-space cubemap `(face, u_ndc, v_ndc)` coordinate into an unnormalized ray
/// direction following the WebGPU cubemap layer convention (`0 = +X`, `1 = -X`, `2 = +Y`,
/// `3 = -Y`, `4 = +Z`, `5 = -Z`), with clip-space `u_ndc, v_ndc` in `-1.0..=1.0` (`+u_ndc` right,
/// `+v_ndc` up).
///
/// Out-of-range `face >= 6` values wrap modulo `6`.
#[inline]
pub fn cubemap_face_direction(face: u32, u_ndc: f32, v_ndc: f32) -> Vec3 {
    let u = if u_ndc.is_finite() { u_ndc } else { 0.0 };
    let v = if v_ndc.is_finite() { v_ndc } else { 0.0 };
    match face % 6 {
        0 => Vec3::new(1.0, v, -u),
        1 => Vec3::new(-1.0, v, u),
        2 => Vec3::new(u, 1.0, -v),
        3 => Vec3::new(u, -1.0, v),
        4 => Vec3::new(u, v, 1.0),
        _ => Vec3::new(-u, v, -1.0),
    }
}

/// Immutable, `Arc`-backed equirectangular (`2:1` latitude-longitude) linear HDR RGB environment
/// image for Image-Based Lighting (IBL) and skybox rendering.
///
/// Each newly constructed [`EnvironmentMap`] receives a unique monotonically increasing
/// [`EnvironmentMap::content_id`] so `relic-render` can cache prefiltered specular and diffuse
/// irradiance cubemaps on the GPU in `O(1)`.
#[derive(Clone, Debug)]
pub struct EnvironmentMap {
    width: u32,
    height: u32,
    pixels: Arc<[[f32; 3]]>,
    content_id: u64,
}

impl PartialEq for EnvironmentMap {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && (self.content_id == other.content_id
                || Arc::ptr_eq(&self.pixels, &other.pixels)
                || self.pixels[..] == other.pixels[..])
    }
}

impl EnvironmentMap {
    /// Creates an equirectangular linear HDR environment map when `width > 0`, `height > 0`, and
    /// `pixels.len() == width * height`.
    pub fn try_from_rgb_f32(width: u32, height: u32, pixels: Vec<[f32; 3]>) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let expected = (width as usize).checked_mul(height as usize)?;
        if pixels.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            pixels: Arc::from(pixels),
            content_id: next_env_content_id(),
        })
    }

    /// Creates an equirectangular linear HDR environment map, falling back to a `1 × 1` black map
    /// if the dimensions are zero or `pixels.len() != width * height`.
    pub fn from_rgb_f32(width: u32, height: u32, pixels: Vec<[f32; 3]>) -> Self {
        Self::try_from_rgb_f32(width, height, pixels)
            .unwrap_or_else(|| Self::solid([0.0, 0.0, 0.0]))
    }

    /// Creates a `1 × 1` uniform linear HDR environment map.
    pub fn solid(linear_rgb: [f32; 3]) -> Self {
        Self {
            width: 1,
            height: 1,
            pixels: Arc::from([linear_rgb].as_slice()),
            content_id: next_env_content_id(),
        }
    }

    /// Decodes a Radiance `.hdr` (`RGBE`) byte stream into an [`EnvironmentMap`].
    #[inline]
    pub fn parse_hdr(bytes: &[u8]) -> Result<Self, AssetError> {
        parse_hdr(bytes)
    }

    /// Loads and decodes a Radiance `.hdr` (`RGBE`) file from `path`.
    #[inline]
    pub fn load_hdr_from_path(path: impl AsRef<Path>) -> Result<Self, AssetError> {
        load_hdr_from_path(path)
    }

    /// Encodes this environment map into Radiance `.hdr` (`32-bit_rle_rgbe`) bytes.
    #[inline]
    pub fn to_hdr_bytes(&self) -> Vec<u8> {
        write_hdr(self)
    }

    /// Monotonically assigned revision identifier for `O(1)` GPU cubemap convolution caching.
    #[inline]
    pub fn content_id(&self) -> u64 {
        self.content_id
    }

    /// Width of the equirectangular image in texels (`>= 1`).
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height of the equirectangular image in texels (`>= 1`).
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Tightly packed row-major (`top = +Y` north pole to `bottom = -Y` south pole) linear HDR RGB
    /// pixels (`width * height` elements).
    #[inline]
    pub fn pixels(&self) -> &[[f32; 3]] {
        &self.pixels
    }

    /// Bilinearly samples the equirectangular map at normalized coordinates `(u, v)`, wrapping
    /// horizontally across `u` (`0.0..1.0` azimuth) and clamping vertically on `v` (`0.0` = `+Y`
    /// zenith, `1.0` = `-Y` nadir).
    pub fn sample_uv(&self, u: f32, v: f32) -> [f32; 3] {
        let u_wrapped = if u.is_finite() { fract(u) } else { 0.0 };
        let v_clamped = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let w = self.width as usize;
        let h = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;

        let fx = u_wrapped * wf - 0.5;
        let x0_floor = fx.floor();
        let tx = fx - x0_floor;
        let wi = i64::from(self.width);
        let x0_i = x0_floor as i64;
        let x0 = x0_i.rem_euclid(wi) as usize;
        let x1 = (x0_i + 1).rem_euclid(wi) as usize;

        let fy = (v_clamped * hf - 0.5).clamp(0.0, (hf - 1.0).max(0.0));
        let y0_floor = fy.floor();
        let ty = fy - y0_floor;
        let y0 = (y0_floor as usize).min(h - 1);
        let y1 = (y0 + 1).min(h - 1);

        let p00 = self.pixels[y0 * w + x0];
        let p10 = self.pixels[y0 * w + x1];
        let p01 = self.pixels[y1 * w + x0];
        let p11 = self.pixels[y1 * w + x1];

        let top = lerp_rgb(p00, p10, tx);
        let bot = lerp_rgb(p01, p11, tx);
        lerp_rgb(top, bot, ty)
    }

    /// Bilinearly samples the equirectangular map along world-space ray direction `dir`
    /// (`u = atan2(dir.z, dir.x) / TAU + 0.5`, `v = acos(clamp(dir.y, -1, 1)) / PI`).
    #[inline]
    pub fn sample_direction(&self, dir: Vec3) -> [f32; 3] {
        let d = dir.normalize_or(Vec3::Y);
        let u = d.z.atan2(d.x) / TAU + 0.5;
        let v = d.y.clamp(-1.0, 1.0).acos() / PI;
        self.sample_uv(u, v)
    }

    /// Samples the environment along the standard WebGPU cubemap ray for `face` (`0..=5`: `+X`,
    /// `-X`, `+Y`, `-Y`, `+Z`, `-Z`) at clip-space coordinates `u_ndc, v_ndc` in `-1.0..=1.0`.
    #[inline]
    pub fn sample_cubemap_face(&self, face: u32, u_ndc: f32, v_ndc: f32) -> [f32; 3] {
        self.sample_direction(cubemap_face_direction(face, u_ndc, v_ndc))
    }

    /// Generates a deterministic procedural HDR **Photographic Studio Softbox** equirectangular
    /// map featuring an overhead warm key softbox (`~ 6.0` HDR radiance), a cool cyan rim light
    /// panel (`~ 3.2`), a subtle warm bounce fill card, and a dark slate studio floor.
    pub fn studio_softbox(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let key_dir = Vec3::new(-0.36, 0.85, 0.38).normalize();
        let rim_dir = Vec3::new(0.78, 0.28, -0.56).normalize();
        let fill_dir = Vec3::new(-0.74, 0.20, -0.64).normalize();

        generate_equirectangular(w, h, |dir| {
            // Base studio cyclorama + dark slate floor.
            let sky_t = smoothstep(-0.08, 0.55, dir.y);
            let floor = [0.018, 0.020, 0.026];
            let ceiling = [0.075, 0.085, 0.108];
            let mut rgb = lerp_rgb(floor, ceiling, sky_t);

            // Subtle neutral-blue horizon sweep line.
            let horizon = (-22.0 * dir.y * dir.y).exp();
            rgb[0] += 0.075 * horizon;
            rgb[1] += 0.090 * horizon;
            rgb[2] += 0.125 * horizon;

            // Overhead warm key softbox (~6.0 peak linear HDR radiance).
            let key_cos = dir.dot(key_dir);
            let key_panel = smoothstep(0.74, 0.93, key_cos);
            let key_halo = key_cos.max(0.0).powf(6.0) * 0.25;
            let key_weight = key_panel + key_halo;
            rgb[0] += 6.10 * key_weight;
            rgb[1] += 5.55 * key_weight;
            rgb[2] += 4.75 * key_weight;

            // Cool cyan rim light panel (~3.2 peak linear HDR radiance).
            let rim_cos = dir.dot(rim_dir);
            let rim_panel = smoothstep(0.80, 0.95, rim_cos);
            let rim_halo = rim_cos.max(0.0).powf(8.0) * 0.18;
            let rim_weight = rim_panel + rim_halo;
            rgb[0] += 1.85 * rim_weight;
            rgb[1] += 2.95 * rim_weight;
            rgb[2] += 3.35 * rim_weight;

            // Warm fill card on the opposing flank.
            let fill_cos = dir.dot(fill_dir);
            let fill_panel = smoothstep(0.78, 0.94, fill_cos);
            rgb[0] += 1.15 * fill_panel;
            rgb[1] += 0.96 * fill_panel;
            rgb[2] += 0.78 * fill_panel;

            rgb
        })
    }

    /// Generates an analytical HDR **Atmospheric Sunset Sky** equirectangular map with Rayleigh
    /// zenith-to-horizon scattering, anisotropic Mie solar aureole, a blazing HDR solar disc
    /// (`intensity ~ 18.0`) aligned with `sun_dir`, golden horizon glow, and warm ground bounce.
    pub fn sunset_sky(width: u32, height: u32, sun_dir: Vec3) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let sun = sun_dir.normalize_or(Vec3::new(0.45, 0.22, 0.86).normalize());

        generate_equirectangular(w, h, |dir| {
            let cos_sun = dir.dot(sun).clamp(-1.0, 1.0);
            let sun_pos = cos_sun.max(0.0);

            if dir.y >= 0.0 {
                let zenith_t = dir.y.clamp(0.0, 1.0);
                let horizon_t = (1.0 - zenith_t).powf(3.0);

                // Rayleigh sky gradient from deep twilight cobalt zenith to warm amber horizon.
                let zenith_rgb = [0.065, 0.145, 0.420];
                let horizon_rgb = [1.180, 0.460, 0.175];
                let mut rgb = lerp_rgb(zenith_rgb, horizon_rgb, horizon_t);

                // Azimuthal golden horizon glow concentrated toward the sun's bearing.
                let horiz_band = (-9.0 * zenith_t).exp() * (0.35 + 0.65 * sun_pos.powf(2.0));
                rgb[0] += 1.05 * horiz_band;
                rgb[1] += 0.48 * horiz_band;
                rgb[2] += 0.14 * horiz_band;

                // Forward Mie scattering aureole around the solar disc.
                let mie_wide = sun_pos.powf(8.0) * 1.10;
                let mie_tight = sun_pos.powf(48.0) * 2.60;
                rgb[0] += 1.25 * mie_wide + 1.35 * mie_tight;
                rgb[1] += 0.72 * mie_wide + 0.98 * mie_tight;
                rgb[2] += 0.30 * mie_wide + 0.55 * mie_tight;

                // Blazing HDR solar disc (peak radiance ~ 18.0..21.0).
                let disc = smoothstep(0.9945, 0.9990, cos_sun);
                rgb[0] += 18.5 * disc;
                rgb[1] += 15.8 * disc;
                rgb[2] += 11.6 * disc;

                rgb
            } else {
                // Warm ground bounce + subtle specular sun-path sheen near the horizon.
                let down = (-dir.y).clamp(0.0, 1.0);
                let horizon_ground = [0.34, 0.17, 0.09];
                let nadir_ground = [0.055, 0.040, 0.035];
                let mut rgb = lerp_rgb(horizon_ground, nadir_ground, down.powf(0.55));

                let refl_dir = Vec3::new(dir.x, -dir.y, dir.z).normalize_or(Vec3::Y);
                let shimmer = refl_dir.dot(sun).max(0.0).powf(20.0) * (-8.0 * down).exp();
                rgb[0] += 1.60 * shimmer;
                rgb[1] += 0.85 * shimmer;
                rgb[2] += 0.35 * shimmer;

                rgb
            }
        })
    }

    /// Generates a procedural HDR **Nebula Studio** equirectangular map combining deep obsidian
    /// space with sweeping Relic-gold, cyan, and magenta HDR light ribbons and deterministic stars.
    pub fn nebula_studio(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let gold_axis = Vec3::new(0.28, 0.82, -0.50).normalize();
        let cyan_axis = Vec3::new(-0.62, 0.48, 0.62).normalize();
        let magenta_axis = Vec3::new(0.52, -0.35, 0.78).normalize();

        generate_equirectangular(w, h, |dir| {
            // Deep obsidian space base.
            let mut rgb = [0.009, 0.011, 0.020];

            // Gold great-circle studio ribbon (~4.8 HDR peak).
            let gold_plane = dir.dot(gold_axis) + 0.14 * (dir.x * 3.0 + dir.z * 2.0).sin();
            let gold_ribbon = (-26.0 * gold_plane * gold_plane).exp();
            let gold_hotspot =
                smoothstep(0.55, 0.96, dir.dot(Vec3::new(-0.4, 0.55, 0.73).normalize()));
            let gold_w = gold_ribbon * (0.45 + 0.85 * gold_hotspot);
            rgb[0] += 4.80 * gold_w;
            rgb[1] += 3.55 * gold_w;
            rgb[2] += 1.25 * gold_w;

            // Cyan counter-ribbon (~3.6 HDR peak).
            let cyan_plane = dir.dot(cyan_axis) - 0.12 * (dir.y * 3.5 - dir.x * 2.0).cos();
            let cyan_ribbon = (-30.0 * cyan_plane * cyan_plane).exp();
            rgb[0] += 0.75 * cyan_ribbon;
            rgb[1] += 3.20 * cyan_ribbon;
            rgb[2] += 3.85 * cyan_ribbon;

            // Magenta nebula filament (~2.6 HDR peak).
            let mag_plane = dir.dot(magenta_axis) + 0.16 * (dir.z * 4.0).sin();
            let mag_ribbon = (-22.0 * mag_plane * mag_plane).exp() * 0.85;
            rgb[0] += 2.75 * mag_ribbon;
            rgb[1] += 0.55 * mag_ribbon;
            rgb[2] += 2.25 * mag_ribbon;

            // Deterministic HDR starfield across quantized spherical cells.
            let cell_u = ((dir.z.atan2(dir.x) / TAU + 0.5) * 180.0).floor() as i32;
            let cell_v = ((dir.y.clamp(-1.0, 1.0).acos() / PI) * 90.0).floor() as i32;
            let star_seed = hash(cell_u.wrapping_mul(193) ^ cell_v.wrapping_mul(389), 41);
            if star_seed > 0.986 {
                let star_amp = 2.0 + 6.5 * hash(cell_u + 17, cell_v + 73);
                let tint = hash(cell_v + 11, cell_u + 29);
                rgb[0] += star_amp * (0.85 + 0.30 * tint);
                rgb[1] += star_amp * 0.92;
                rgb[2] += star_amp * (1.15 - 0.25 * tint);
            }

            rgb
        })
    }
}

fn generate_equirectangular(
    width: u32,
    height: u32,
    mut eval: impl FnMut(Vec3) -> [f32; 3],
) -> EnvironmentMap {
    let wf = width as f32;
    let hf = height as f32;
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        let v = (y as f32 + 0.5) / hf;
        let theta = v * PI;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for x in 0..width {
            let u = (x as f32 + 0.5) / wf;
            let phi = (u - 0.5) * TAU;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let dir = Vec3::new(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
            let c = eval(dir);
            pixels.push([
                sanitize_hdr_channel(c[0]),
                sanitize_hdr_channel(c[1]),
                sanitize_hdr_channel(c[2]),
            ]);
        }
    }
    EnvironmentMap {
        width,
        height,
        pixels: Arc::from(pixels),
        content_id: next_env_content_id(),
    }
}

#[inline]
fn sanitize_hdr_channel(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

// ============================================================================
// Radiance `.hdr` (RGBE) Parser & Writer
// ============================================================================

const fn build_rgbe_scale_lut() -> [f64; 256] {
    let mut lut = [0.0_f64; 256];
    let mut e = 1_usize;
    while e < 256 {
        // Exact IEEE-754 representation of `2.0_f64.powi(e - 128 - 8)` (`e + 887` in `888..=1142`).
        lut[e] = f64::from_bits(((e as u64) + 887) << 52);
        e += 1;
    }
    lut
}

const RGBE_SCALE_LUT: [f64; 256] = build_rgbe_scale_lut();

#[inline]
fn rgbe_to_rgb([r, g, b, e]: [u8; 4]) -> [f32; 3] {
    let scale = RGBE_SCALE_LUT[usize::from(e)];
    [
        ((f64::from(r) + 0.5) * scale) as f32,
        ((f64::from(g) + 0.5) * scale) as f32,
        ((f64::from(b) + 0.5) * scale) as f32,
    ]
}

#[inline]
fn rgb_to_rgbe([r, g, b]: [f32; 3]) -> [u8; 4] {
    let r = sanitize_hdr_channel(r);
    let g = sanitize_hdr_channel(g);
    let b = sanitize_hdr_channel(b);
    let max_c = r.max(g).max(b);
    if max_c <= 1e-32 {
        return [0, 0, 0, 0];
    }

    // Extract normal IEEE-754 base-2 exponent so `max_c` lies in `[0.5 * 2^exp, 1.0 * 2^exp)`.
    let biased = ((max_c.to_bits() >> 23) & 0xff) as i32;
    let exp = biased - 126;
    let rgbe_exp = exp + 128;
    if rgbe_exp <= 0 {
        return [0, 0, 0, 0];
    }
    if rgbe_exp > 255 {
        return [255, 255, 255, 255];
    }

    let scale = 2.0_f64.powi(8 - exp);
    let qr = (f64::from(r) * scale).floor().clamp(0.0, 255.0) as u8;
    let qg = (f64::from(g) * scale).floor().clamp(0.0, 255.0) as u8;
    let qb = (f64::from(b) * scale).floor().clamp(0.0, 255.0) as u8;
    [qr, qg, qb, rgbe_exp as u8]
}

fn read_hdr_ascii_line<'a>(bytes: &'a [u8], cursor: &mut usize) -> Result<&'a str, AssetError> {
    let tail = bytes.get(*cursor..).ok_or_else(|| {
        AssetError::MalformedHdr(String::from("unexpected end of file in HDR header"))
    })?;
    let nl_pos = tail.iter().position(|&b| b == b'\n').ok_or_else(|| {
        AssetError::MalformedHdr(String::from("missing newline in Radiance HDR header"))
    })?;
    let mut line_bytes = &tail[..nl_pos];
    if let Some(stripped) = line_bytes.strip_suffix(b"\r") {
        line_bytes = stripped;
    }
    *cursor += nl_pos + 1;
    std::str::from_utf8(line_bytes).map_err(|_| {
        AssetError::MalformedHdr(String::from("non-ASCII bytes in Radiance HDR header"))
    })
}

struct HdrResolution {
    width: u32,
    height: u32,
    flip_x: bool,
    flip_y: bool,
    total_pixels: usize,
}

fn parse_hdr_header(bytes: &[u8], cursor: &mut usize) -> Result<(), AssetError> {
    if bytes.is_empty() {
        return Err(AssetError::MalformedHdr(String::from("empty HDR input")));
    }

    let mut line_count = 0usize;
    let mut saw_signature = false;

    loop {
        if line_count >= MAX_HDR_HEADER_LINES {
            return Err(AssetError::MalformedHdr(String::from(
                "Radiance HDR header exceeds maximum line limit without blank separator",
            )));
        }
        let line = read_hdr_ascii_line(bytes, cursor)?;
        if line.is_empty() {
            if line_count == 0 {
                return Err(AssetError::MalformedHdr(String::from(
                    "Radiance HDR file starts with an empty header",
                )));
            }
            break;
        }
        line_count += 1;

        if line.starts_with("#?") {
            saw_signature = true;
        } else if !line.starts_with('#')
            && let Some((key, value)) = line.split_once('=')
            && key.trim().eq_ignore_ascii_case("FORMAT")
        {
            let v = value.trim();
            if v.eq_ignore_ascii_case("32-bit_rle_rgbe") {
                saw_signature = true;
            } else {
                return Err(AssetError::MalformedHdr(format!(
                    "unsupported Radiance HDR FORMAT '{v}'"
                )));
            }
        }
    }

    if !saw_signature {
        return Err(AssetError::MalformedHdr(String::from(
            "missing #?RADIANCE/#?RGBE signature or FORMAT=32-bit_rle_rgbe header",
        )));
    }
    Ok(())
}

fn parse_hdr_resolution(bytes: &[u8], cursor: &mut usize) -> Result<HdrResolution, AssetError> {
    // Parse resolution line: e.g. `-Y 512 +X 1024` or `+Y 32 +X 64`.
    let res_line = read_hdr_ascii_line(bytes, cursor)?;
    let mut parts = res_line.split_whitespace();
    let (Some(y_tag), Some(h_str), Some(x_tag), Some(w_str)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(AssetError::MalformedHdr(format!(
            "invalid HDR resolution line '{res_line}'"
        )));
    };
    if parts.next().is_some() {
        return Err(AssetError::MalformedHdr(format!(
            "unexpected trailing tokens in HDR resolution line '{res_line}'"
        )));
    }

    let flip_y = match y_tag {
        "-Y" => false,
        "+Y" => true,
        _ => {
            return Err(AssetError::MalformedHdr(format!(
                "unsupported vertical orientation '{y_tag}' in HDR resolution line"
            )));
        }
    };
    let flip_x = match x_tag {
        "+X" => false,
        "-X" => true,
        _ => {
            return Err(AssetError::MalformedHdr(format!(
                "unsupported horizontal orientation '{x_tag}' in HDR resolution line"
            )));
        }
    };

    let height = h_str.parse::<u32>().map_err(|_| {
        AssetError::MalformedHdr(format!("invalid HDR height '{h_str}' in resolution line"))
    })?;
    let width = w_str.parse::<u32>().map_err(|_| {
        AssetError::MalformedHdr(format!("invalid HDR width '{w_str}' in resolution line"))
    })?;
    if width == 0 || height == 0 {
        return Err(AssetError::MalformedHdr(String::from(
            "HDR dimensions must be non-zero",
        )));
    }

    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .filter(|&n| n <= MAX_HDR_PIXELS)
        .ok_or_else(|| {
            AssetError::MalformedHdr(format!("HDR dimensions {width}x{height} exceed limit"))
        })?;

    Ok(HdrResolution {
        width,
        height,
        flip_x,
        flip_y,
        total_pixels,
    })
}

fn is_adaptive_rle_scanline(bytes: &[u8], cursor: usize, width: u32) -> Result<bool, AssetError> {
    let Some(&[b0, b1, b2, b3]) = bytes
        .get(cursor..cursor + 4)
        .and_then(|s| s.first_chunk::<4>())
    else {
        return Ok(false);
    };
    if b0 == 2 && b1 == 2 && (b2 & 0x80) == 0 {
        let encoded_w = (u32::from(b2) << 8) | u32::from(b3);
        if encoded_w != width {
            return Err(AssetError::MalformedHdr(format!(
                "RLE scanline width {encoded_w} does not match header width {width}"
            )));
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

fn decode_rle_channel(bytes: &[u8], cursor: &mut usize, dst: &mut [u8]) -> Result<(), AssetError> {
    let w = dst.len();
    let mut x = 0usize;
    while x < w {
        let code = *bytes.get(*cursor).ok_or_else(|| {
            AssetError::MalformedHdr(String::from("truncated HDR RLE control byte"))
        })?;
        *cursor += 1;

        if code > 128 {
            let count = usize::from(code - 128);
            if x + count > w {
                return Err(AssetError::MalformedHdr(String::from(
                    "HDR RLE repeat run overflows scanline width",
                )));
            }
            let val = *bytes.get(*cursor).ok_or_else(|| {
                AssetError::MalformedHdr(String::from("truncated HDR RLE repeat value"))
            })?;
            *cursor += 1;
            dst[x..x + count].fill(val);
            x += count;
        } else {
            let count = usize::from(code);
            if count == 0 || x + count > w {
                return Err(AssetError::MalformedHdr(String::from(
                    "invalid or overflowing HDR RLE literal run length",
                )));
            }
            let literals = bytes.get(*cursor..*cursor + count).ok_or_else(|| {
                AssetError::MalformedHdr(String::from("truncated HDR RLE literal payload"))
            })?;
            *cursor += count;
            dst[x..x + count].copy_from_slice(literals);
            x += count;
        }
    }
    Ok(())
}

fn decode_rle_scanline_into(
    bytes: &[u8],
    cursor: &mut usize,
    planar: &mut [u8],
    dst_slice: &mut [[f32; 3]],
    flip_x: bool,
) -> Result<(), AssetError> {
    let w = dst_slice.len();
    *cursor += 4;
    let (ch_r, rest) = planar.split_at_mut(w);
    let (ch_g, rest) = rest.split_at_mut(w);
    let (ch_b, ch_e) = rest.split_at_mut(w);
    decode_rle_channel(bytes, cursor, ch_r)?;
    decode_rle_channel(bytes, cursor, ch_g)?;
    decode_rle_channel(bytes, cursor, ch_b)?;
    decode_rle_channel(bytes, cursor, ch_e)?;

    if flip_x {
        for x in 0..w {
            dst_slice[w - 1 - x] = rgbe_to_rgb([ch_r[x], ch_g[x], ch_b[x], ch_e[x]]);
        }
    } else {
        for x in 0..w {
            dst_slice[x] = rgbe_to_rgb([ch_r[x], ch_g[x], ch_b[x], ch_e[x]]);
        }
    }
    Ok(())
}

fn decode_flat_scanline_into(
    bytes: &[u8],
    cursor: &mut usize,
    dst_slice: &mut [[f32; 3]],
    flip_x: bool,
) -> Result<(), AssetError> {
    let w = dst_slice.len();
    let row_bytes_len = w
        .checked_mul(4)
        .ok_or_else(|| AssetError::MalformedHdr(String::from("HDR scanline byte size overflow")))?;
    let raw = bytes.get(*cursor..*cursor + row_bytes_len).ok_or_else(|| {
        AssetError::MalformedHdr(String::from("truncated uncompressed RGBE scanline"))
    })?;
    *cursor += row_bytes_len;

    let chunks = raw.as_chunks::<4>().0;
    if flip_x {
        for (x, &rgbe) in chunks.iter().enumerate() {
            dst_slice[w - 1 - x] = rgbe_to_rgb(rgbe);
        }
    } else {
        for (dst, &rgbe) in dst_slice.iter_mut().zip(chunks) {
            *dst = rgbe_to_rgb(rgbe);
        }
    }
    Ok(())
}

/// Decodes a Radiance `.hdr` (`32-bit_rle_rgbe`) byte buffer into a linear HDR [`EnvironmentMap`].
///
/// Supports `#?RADIANCE` and `#?RGBE` headers, both `\n` and `\r\n` line endings, `-Y`/`+Y` and
/// `+X`/`-X` resolution lines, adaptive 4-channel scanline RLE, and uncompressed flat RGBE pixels.
pub fn parse_hdr(bytes: &[u8]) -> Result<EnvironmentMap, AssetError> {
    let mut cursor = 0usize;
    parse_hdr_header(bytes, &mut cursor)?;
    let res = parse_hdr_resolution(bytes, &mut cursor)?;

    let w_usize = res.width as usize;
    let h_usize = res.height as usize;
    let mut pixels = vec![[0.0_f32; 3]; res.total_pixels];
    let mut planar = vec![0u8; w_usize * 4];

    for row in 0..h_usize {
        let dst_row = if res.flip_y { h_usize - 1 - row } else { row };
        let dst_slice = &mut pixels[dst_row * w_usize..(dst_row + 1) * w_usize];
        if is_adaptive_rle_scanline(bytes, cursor, res.width)? {
            decode_rle_scanline_into(bytes, &mut cursor, &mut planar, dst_slice, res.flip_x)?;
        } else {
            decode_flat_scanline_into(bytes, &mut cursor, dst_slice, res.flip_x)?;
        }
    }

    Ok(EnvironmentMap {
        width: res.width,
        height: res.height,
        pixels: Arc::from(pixels),
        content_id: next_env_content_id(),
    })
}

/// Loads and decodes a Radiance `.hdr` (`RGBE`) file from `path`.
pub fn load_hdr_from_path(path: impl AsRef<Path>) -> Result<EnvironmentMap, AssetError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| AssetError::Io(format!("{}: {e}", path.display())))?;
    parse_hdr(&bytes)
}

fn encode_rle_channel(buf: &[u8], out: &mut Vec<u8>) {
    let len = buf.len();
    let mut cur = 0usize;
    while cur < len {
        let mut run_len = 1usize;
        while cur + run_len < len && run_len < 127 && buf[cur + run_len] == buf[cur] {
            run_len += 1;
        }
        if run_len >= 4 {
            out.push((128 + run_len) as u8);
            out.push(buf[cur]);
            cur += run_len;
        } else {
            let start = cur;
            cur += run_len;
            while cur < len && (cur - start) < 128 {
                let mut next_run = 1usize;
                while cur + next_run < len && next_run < 4 && buf[cur + next_run] == buf[cur] {
                    next_run += 1;
                }
                if next_run >= 4 {
                    break;
                }
                let step = next_run.min(128 - (cur - start));
                cur += step;
            }
            let lit_len = cur - start;
            out.push(lit_len as u8);
            out.extend_from_slice(&buf[start..cur]);
        }
    }
}

/// Encodes `env` as a valid Radiance `.hdr` (`FORMAT=32-bit_rle_rgbe`) byte buffer using adaptive
/// 4-channel scanline RLE (falling back to uncompressed flat RGBE for widths outside `8..=32767`
/// per the Radiance specification).
pub fn write_hdr(env: &EnvironmentMap) -> Vec<u8> {
    let width = env.width();
    let height = env.height();
    let w_usize = width as usize;
    let h_usize = height as usize;

    let header = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n");
    let mut out = Vec::with_capacity(header.len() + w_usize * h_usize * 4);
    out.extend_from_slice(header.as_bytes());

    let use_rle = (8..=0x7fff).contains(&width);
    let src = env.pixels();

    if use_rle {
        let mut chan_r = vec![0u8; w_usize];
        let mut chan_g = vec![0u8; w_usize];
        let mut chan_b = vec![0u8; w_usize];
        let mut chan_e = vec![0u8; w_usize];
        let rle_header = [2u8, 2u8, (width >> 8) as u8, (width & 0xff) as u8];

        for row in 0..h_usize {
            let row_pixels = &src[row * w_usize..(row + 1) * w_usize];
            for (x, &rgb) in row_pixels.iter().enumerate() {
                let [r, g, b, e] = rgb_to_rgbe(rgb);
                chan_r[x] = r;
                chan_g[x] = g;
                chan_b[x] = b;
                chan_e[x] = e;
            }
            out.extend_from_slice(&rle_header);
            encode_rle_channel(&chan_r, &mut out);
            encode_rle_channel(&chan_g, &mut out);
            encode_rle_channel(&chan_b, &mut out);
            encode_rle_channel(&chan_e, &mut out);
        }
    } else {
        for &rgb in src {
            out.extend_from_slice(&rgb_to_rgbe(rgb));
        }
    }

    out
}

// ============================================================================
// EnvironmentConfig
// ============================================================================

/// Scene-level Image-Based Lighting (IBL) and HDR skybox configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentConfig {
    /// Shared equirectangular HDR environment map.
    pub map: Arc<EnvironmentMap>,
    /// Multiplier applied to diffuse irradiance and specular prefiltered IBL reflections (`1.0` by default).
    pub intensity: f32,
    /// Horizontal yaw rotation of the environment map around world `+Y` in radians (`0.0` by default).
    pub rotation_yaw: f32,
    /// Whether the renderer draws [`Self::map`] as the background skybox (`true` by default).
    pub render_skybox: bool,
    /// Skybox mip blur factor in `0.0..=1.0` (`0.0` = sharp mip `0`, `1.0` = maximally blurred backdrop).
    pub background_blur: f32,
    /// Exposure/radiance multiplier applied specifically to the rendered skybox backdrop (`1.0` by default).
    pub background_intensity: f32,
}

impl EnvironmentConfig {
    /// Wraps `map` in an `Arc` with default `intensity = 1.0`, `rotation_yaw = 0.0`,
    /// `render_skybox = true`, `background_blur = 0.0`, and `background_intensity = 1.0`.
    pub fn new(map: EnvironmentMap) -> Self {
        Self::from_arc(Arc::new(map))
    }

    /// Creates an [`EnvironmentConfig`] referencing an existing `Arc<EnvironmentMap>`.
    pub fn from_arc(map: Arc<EnvironmentMap>) -> Self {
        Self {
            map,
            intensity: 1.0,
            rotation_yaw: 0.0,
            render_skybox: true,
            background_blur: 0.0,
            background_intensity: 1.0,
        }
    }

    /// Sets the IBL reflection and irradiance intensity multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = if intensity > 0.0 { intensity } else { 0.0 };
        self
    }

    /// Sets the horizontal yaw rotation around world `+Y` in radians.
    #[inline]
    #[must_use]
    pub const fn with_rotation_yaw(mut self, rotation_yaw: f32) -> Self {
        self.rotation_yaw = rotation_yaw;
        self
    }

    /// Enables or disables rendering the environment as the background skybox.
    #[inline]
    #[must_use]
    pub const fn with_skybox(mut self, render_skybox: bool) -> Self {
        self.render_skybox = render_skybox;
        self
    }

    /// Sets the skybox mip blur factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_background_blur(mut self, blur: f32) -> Self {
        self.background_blur = blur.clamp(0.0, 1.0);
        self
    }

    /// Sets the skybox background radiance multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_background_intensity(mut self, intensity: f32) -> Self {
        self.background_intensity = if intensity > 0.0 { intensity } else { 0.0 };
        self
    }
}

impl From<EnvironmentMap> for EnvironmentConfig {
    #[inline]
    fn from(map: EnvironmentMap) -> Self {
        Self::new(map)
    }
}

impl From<Arc<EnvironmentMap>> for EnvironmentConfig {
    #[inline]
    fn from(map: Arc<EnvironmentMap>) -> Self {
        Self::from_arc(map)
    }
}

/// Built-in procedural linear HDR environment presets with process-wide memoized
/// [`Arc<EnvironmentMap>`] storage so GPU IBL cubemaps convolve only once per preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EnvPreset {
    /// Warm overhead studio softbox, cool cyan rim panel, warm bounce card, and dark cyclorama.
    #[default]
    StudioSoftbox,
    /// Analytical Rayleigh/Mie sunset sky with an HDR solar disc and warm ground bounce.
    Sunset,
    /// Deep obsidian space with sweeping gold, cyan, and magenta HDR light ribbons and stars.
    Nebula,
}

impl EnvPreset {
    /// All built-in HDR environment presets in canonical display order.
    pub const ALL: [Self; 3] = [Self::StudioSoftbox, Self::Sunset, Self::Nebula];

    /// Human-readable display label for UI switchers and debug inspectors.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StudioSoftbox => "Studio Softbox",
            Self::Sunset => "Sunset",
            Self::Nebula => "Nebula",
        }
    }

    /// Returns the shared process-wide `256 × 128` linear HDR [`EnvironmentMap`] for this preset.
    ///
    /// Repeated calls return the exact same [`Arc`] allocation and [`EnvironmentMap::content_id`],
    /// keeping GPU IBL specular and irradiance cubemap caches `100%` hot across frames and scenes.
    pub fn map(self) -> Arc<EnvironmentMap> {
        static SOFTBOX: OnceLock<Arc<EnvironmentMap>> = OnceLock::new();
        static SUNSET: OnceLock<Arc<EnvironmentMap>> = OnceLock::new();
        static NEBULA: OnceLock<Arc<EnvironmentMap>> = OnceLock::new();

        match self {
            Self::StudioSoftbox => Arc::clone(
                SOFTBOX.get_or_init(|| Arc::new(EnvironmentMap::studio_softbox(256, 128))),
            ),
            Self::Sunset => Arc::clone(SUNSET.get_or_init(|| {
                let sun = Vec3::new(0.45, 0.22, 0.86).normalize();
                Arc::new(EnvironmentMap::sunset_sky(256, 128, sun))
            })),
            Self::Nebula => {
                Arc::clone(NEBULA.get_or_init(|| Arc::new(EnvironmentMap::nebula_studio(256, 128))))
            }
        }
    }

    /// Builds a default [`EnvironmentConfig`] backed by [`Self::map`].
    #[inline]
    pub fn config(self) -> EnvironmentConfig {
        EnvironmentConfig::from_arc(self.map())
    }
}

impl From<EnvPreset> for EnvironmentConfig {
    #[inline]
    fn from(preset: EnvPreset) -> Self {
        preset.config()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak_channel(env: &EnvironmentMap) -> f32 {
        env.pixels()
            .iter()
            .flat_map(|px| px.iter().copied())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn hdr_rle_roundtrip_preserves_sunset_sky_dynamic_range_and_idempotence() {
        let sun_dir = Vec3::new(0.42, 0.25, 0.87).normalize();
        let original = EnvironmentMap::sunset_sky(64, 32, sun_dir);
        let orig_peak = peak_channel(&original);
        assert!(
            orig_peak > 14.0,
            "sunset_sky solar disc must exceed HDR 14.0, got {orig_peak}"
        );

        let encoded = write_hdr(&original);
        assert!(encoded.starts_with(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 32 +X 64\n"));

        let decoded = parse_hdr(&encoded).expect("decode RLE Radiance .hdr");
        assert_eq!((decoded.width(), decoded.height()), (64, 32));

        let dec_peak = peak_channel(&decoded);
        assert!(
            dec_peak > 10.0,
            "decoded HDR peak must remain > 10.0, got {dec_peak}"
        );
        assert!(
            (dec_peak - orig_peak).abs() / orig_peak < 0.02,
            "RGBE peak error out of 2% tolerance: {orig_peak} vs {dec_peak}"
        );

        for (a, b) in original.pixels().iter().zip(decoded.pixels().iter()) {
            let max_orig = a[0].max(a[1]).max(a[2]);
            let tol = (max_orig * 0.015).max(1e-3);
            for c in 0..3 {
                assert!(
                    (a[c] - b[c]).abs() <= tol,
                    "channel mismatch: orig {:?} vs decoded {:?} (tol {tol})",
                    a,
                    b
                );
            }
        }

        // Second encode/decode must be bit-identical in RGBE space.
        let reencoded = write_hdr(&decoded);
        assert_eq!(encoded, reencoded);
    }

    #[test]
    fn hdr_parser_decodes_uncompressed_flat_rgbe_crlf_and_plus_y_orientation() {
        // 4x2 uncompressed flat RGBE with CRLF header and `#?RGBE` magic + `+Y` bottom-up rows.
        let mut raw = Vec::from(
            &b"#?RGBE\r\nSOFTWARE=relic-test\r\nFORMAT=32-bit_rle_rgbe\r\n\r\n+Y 2 +X 4\r\n"[..],
        );
        let row_bottom_px = rgb_to_rgbe([0.25, 0.5, 1.0]);
        let row_top_px = rgb_to_rgbe([12.0, 6.0, 3.0]);
        for _ in 0..4 {
            raw.extend_from_slice(&row_bottom_px);
        }
        for _ in 0..4 {
            raw.extend_from_slice(&row_top_px);
        }

        let env = parse_hdr(&raw).expect("parse flat +Y CRLF RGBE");
        assert_eq!((env.width(), env.height()), (4, 2));
        // Because `+Y` flips bottom-to-top into standard top-to-bottom, row 0 is `row_top_px` (~12.0).
        assert!((env.pixels()[0][0] - 12.0).abs() < 0.15);
        assert!((env.pixels()[4][2] - 1.0).abs() < 0.02);
    }

    #[test]
    fn hdr_parser_rejects_malformed_and_truncated_streams_cleanly() {
        assert!(matches!(parse_hdr(b""), Err(AssetError::MalformedHdr(_))));
        assert!(matches!(
            parse_hdr(b"not a radiance file\n\n-Y 2 +X 2\n0000000000000000"),
            Err(AssetError::MalformedHdr(_))
        ));
        assert!(matches!(
            parse_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n\0\0\0\0"),
            Err(AssetError::MalformedHdr(_))
        ));
        // Truncated RLE scanline
        assert!(matches!(
            parse_hdr(b"#?RADIANCE\n\n-Y 1 +X 8\n\x02\x02\x00\x08\x85"),
            Err(AssetError::MalformedHdr(_))
        ));
        // Overflowing RLE repeat count (`128 + 20 > width 8`)
        assert!(matches!(
            parse_hdr(b"#?RADIANCE\n\n-Y 1 +X 8\n\x02\x02\x00\x08\x94\xff"),
            Err(AssetError::MalformedHdr(_))
        ));
        // Mismatched RLE scanline width (`16 != 8`)
        assert!(matches!(
            parse_hdr(b"#?RADIANCE\n\n-Y 1 +X 8\n\x02\x02\x00\x10"),
            Err(AssetError::MalformedHdr(_))
        ));
    }

    #[test]
    fn procedural_presets_sampling_cubemap_faces_and_config_builders_work() {
        let studio = EnvironmentMap::studio_softbox(48, 24);
        assert!(peak_channel(&studio) > 4.5);
        let nebula = EnvironmentMap::nebula_studio(48, 24);
        assert!(peak_channel(&nebula) > 3.5);
        assert_ne!(studio.content_id(), nebula.content_id());
        assert_eq!(studio, studio.clone());
        assert_ne!(studio, nebula);

        // Verify fallback constructor never panics on invalid buffer length.
        assert!(EnvironmentMap::try_from_rgb_f32(0, 4, Vec::new()).is_none());
        assert!(EnvironmentMap::try_from_rgb_f32(2, 2, vec![[1.0; 3]; 3]).is_none());
        let fallback = EnvironmentMap::from_rgb_f32(2, 2, Vec::new());
        assert_eq!((fallback.width(), fallback.height()), (1, 1));

        // Verify cubemap face centers align with (+X, -X, +Y, -Y, +Z, -Z) sample_direction.
        let axes = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        for (face, axis) in axes.into_iter().enumerate() {
            let a = studio.sample_cubemap_face(face as u32, 0.0, 0.0);
            let b = studio.sample_direction(axis);
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-5);
            }
        }

        let cfg = EnvironmentConfig::new(studio)
            .with_intensity(1.4)
            .with_rotation_yaw(0.75)
            .with_skybox(false)
            .with_background_blur(1.5)
            .with_background_intensity(0.8);
        assert!((cfg.intensity - 1.4).abs() < 1e-6);
        assert!((cfg.rotation_yaw - 0.75).abs() < 1e-6);
        assert!(!cfg.render_skybox);
        assert!((cfg.background_blur - 1.0).abs() < 1e-6);
        assert!((cfg.background_intensity - 0.8).abs() < 1e-6);
    }
}
