//! GPU side of [`relic_core::Film`]: the uniform block every forward pass carries and the WGSL
//! that grades a colour by its world position.
//!
//! The film is one branch on a uniform, never a second pipeline: a scene can switch it on, move
//! its patches or fade it without compiling anything, and without a film a shader does one
//! compare per colour. The occlusion stage alone has a second pipeline, compiled ahead, so that a
//! scene without a film rounds exactly as if there were none. The block is a plain
//! `array<vec4<f32>, 19>` in the uniforms a pass already binds, so no pass needs another bind
//! group for it.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Film, Scene};

/// Entries of the block before the patches.
const HEAD: usize = 3;
/// `vec4`s in the block. A pass declares it as the uniform member
/// `film: array<vec4<f32>, 19>` and hands [`film_wgsl`] the expression that names it.
pub(crate) const FILM_VEC4S: usize = HEAD + 2 * Film::MAX_PATCHES;

const _: () = assert!(FILM_VEC4S == 19 && std::mem::size_of::<FilmUniforms>() == 304);

/// Uniform block of the scene's film (304 bytes, 16-byte aligned):
///
/// * `[0]`: grey, number of patches, grain, contrast. A grey of `0.0` means no film.
/// * `[1]`: `xyz` tint.
/// * `[2]`: `xyz` camera eye, for the distance at which the grain fades out.
/// * `[3 + 2 i]`: `xyz` centre and `w` radius of patch `i`.
/// * `[4 + 2 i]`: `x` reciprocal of its fade distance, `y` strength, negative
///   where the patch takes colour away.
///
/// Only patches that change something are stored, so the others cost nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct FilmUniforms {
    data: [[f32; 4]; FILM_VEC4S],
}

impl FilmUniforms {
    /// The block for `film` seen from `eye`; zeroed without a film.
    pub(crate) fn new(film: Option<&Film>, eye: Vec3) -> Self {
        let mut data = [[0.0; 4]; FILM_VEC4S];
        let Some(film) = film.filter(|film| film.effective_grey() > 0.0) else {
            return Self { data };
        };
        let mut count = 0;
        for patch in film.patches.iter().filter(|patch| patch.is_active()) {
            let slot = HEAD + 2 * count;
            let [x, y, z] = patch.center.to_array();
            data[slot] = [x, y, z, patch.radius];
            data[slot + 1] = [
                1.0 / patch.fade_distance(),
                patch.strength.clamp(-1.0, 1.0),
                0.0,
                0.0,
            ];
            count += 1;
        }
        data[0] = [
            film.effective_grey(),
            count as f32,
            film.effective_grain(),
            film.effective_contrast(),
        ];
        data[1] = film.effective_tint().extend(0.0).to_array();
        data[2] = eye.extend(0.0).to_array();
        Self { data }
    }
}

/// A uniform buffer for the public uniforms `U` of a pass, followed by a [`FilmUniforms`]. The
/// shader declares the film as the last member of its block.
pub(crate) fn filmed_uniform_buffer<U: Pod>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (std::mem::size_of::<U>() + std::mem::size_of::<FilmUniforms>()) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Writes a buffer of [`filmed_uniform_buffer`].
pub(crate) fn write_filmed_uniforms<U: Pod>(
    uploader: &mut crate::upload::BufferUploader<'_>,
    buffer: &wgpu::Buffer,
    uniforms: &U,
    film: &FilmUniforms,
) {
    uploader.write_buffer(buffer, 0, bytemuck::bytes_of(uniforms));
    uploader.write_buffer(
        buffer,
        std::mem::size_of::<U>() as u64,
        bytemuck::bytes_of(film),
    );
}

/// What the main view clears to: the background of `scene` as its film shows it.
pub(crate) fn clear_color(scene: &Scene) -> wgpu::Color {
    let [r, g, b] = match &scene.film {
        Some(film) => film.grade_sky(scene.background),
        None => scene.background,
    };
    wgpu::Color {
        r: f64::from(r),
        g: f64::from(g),
        b: f64::from(b),
        a: 1.0,
    }
}

/// The film functions, with `{F}` for the expression that names the block and `{P}` for the
/// prefix of every identifier.
///
/// They use no derivatives and sample no textures, so a shader may call them under any control
/// flow.
const FILM_WGSL: &str = r#"
// What the film does at one point: `x` how much colour it takes away, `y` what the grain
// multiplies the grey by.
fn {P}film_at(world_pos: vec3<f32>) -> vec2<f32> {
    let grey = {F}[0].x;
    if (grey <= 0.0) {
        return vec2<f32>(0.0, 1.0);
    }
    var kept = 0.0;
    var lost = 0.0;
    let count = u32({F}[0].y);
    for (var i = 0u; i < count; i = i + 1u) {
        let sphere = {F}[3u + 2u * i];
        let edge = {F}[4u + 2u * i];
        let t = clamp((sphere.w - distance(world_pos, sphere.xyz)) * edge.x, 0.0, 1.0);
        let weight = edge.y * t * t * (3.0 - 2.0 * t);
        kept = max(kept, weight);
        lost = max(lost, -weight);
    }
    var grain = 1.0;
    if ({F}[0].z > 0.0) {
        let fade = 1.0 - smoothstep(1.0, 5.0, distance(world_pos, {F}[2].xyz));
        if (fade > 0.0) {
            // Cells of 4 mm on axes turned away from the world's, so that no floor or wall lies
            // on a cell boundary, where rounding would make it flicker.
            let q = vec3<f32>(
                dot(world_pos, vec3<f32>(0.36, 0.48, -0.8)),
                dot(world_pos, vec3<f32>(-0.8, 0.6, 0.0)),
                dot(world_pos, vec3<f32>(0.48, 0.64, 0.6)),
            ) * 250.0;
            let cell = bitcast<vec3<u32>>(vec3<i32>(floor(q)));
            var h = (cell.x * 73856093u) ^ (cell.y * 19349663u) ^ (cell.z * 83492791u);
            h = (h ^ (h >> 13u)) * 1274126177u;
            h = h ^ (h >> 16u);
            grain += (f32(h & 0xffffu) / 65535.0 - 0.5) * 0.4 * {F}[0].z * fade;
        }
    }
    return vec2<f32>(grey * (1.0 - kept * (1.0 - lost)), grain);
}

// The linear colour `rgb` graded by `at`, a result of `{P}film_at`.
fn {P}film_grade(rgb: vec3<f32>, at: vec2<f32>) -> vec3<f32> {
    if (at.x <= 0.0) {
        return rgb;
    }
    var luma = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    let contrast = {F}[0].w;
    if (contrast != 1.0) {
        luma = 0.18 * pow(luma / 0.18, contrast);
    }
    return mix(rgb, {F}[1].xyz * (luma * at.y), at.x);
}

// The linear colour `rgb` of something at `world_pos` as the film shows it.
fn {P}film(rgb: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    return {P}film_grade(rgb, {P}film_at(world_pos));
}
"#;

/// What only the built-in shaders need besides [`FILM_WGSL`].
const FILM_EXTRA_WGSL: &str = r#"
// A factor that multiplies light the film has already graded (a mirror image, the scene seen
// through glass or water): its hue goes, its brightness stays.
fn film_filter(factor: vec3<f32>, at: vec2<f32>) -> vec3<f32> {
    if (at.x <= 0.0) {
        return factor;
    }
    return mix(factor, vec3<f32>(dot(factor, vec3<f32>(0.2126, 0.7152, 0.0722))), at.x);
}

// The linear colour `rgb` of the sky in the world direction `dir`.
fn film_sky(rgb: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    return film(rgb, {F}[2].xyz + dir * 1.0e6);
}
"#;

/// The film functions (`film`, `film_at`, `film_grade`, `film_filter`, `film_sky`) reading the
/// block `uniform`, for example `"u.film"`.
pub(crate) fn film_wgsl(uniform: &str) -> String {
    format!("{FILM_WGSL}{FILM_EXTRA_WGSL}")
        .replace("{P}", "")
        .replace("{F}", uniform)
}

/// `film`, `film_at` and `film_grade` with `prefix` before their names, for modules that also
/// hold code of the caller.
pub(crate) fn prefixed_film_wgsl(prefix: &str, uniform: &str) -> String {
    FILM_WGSL.replace("{P}", prefix).replace("{F}", uniform)
}
