//! Screen-space contact shadows ([`ContactShadowConfig`]): a short depth raymarch toward the key
//! light that fills the fine crevice shadows a shadow-map texel is too coarse to resolve.
//!
//! The stage also folds SSAO into the HDR color whenever a later HDR stage (SSR, bokeh) runs, so
//! occlusion is reflected and defocused together with the surfaces it darkens.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use super::config::SsaoConfig;
use super::shaders::{MULTI_BOUNCE_AO_WGSL, VBGI_RECEIVER_WGSL};
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Maximum raymarch steps of the contact-shadow pass.
pub const MAX_CONTACT_SHADOW_STEPS: u32 = 64;

/// Screen-space contact shadow settings for [`super::EffectComposer`].
///
/// The pass needs the key light direction: [`crate::Renderer`] supplies the scene's primary
/// directional light automatically, unless that light's intensity is zero; standalone composers
/// call [`super::EffectComposer::set_contact_shadow_light`]. Without a direction the pass does
/// not run.
///
/// The shadow darkens the finished HDR color of a pixel, so it also dims ambient light, other
/// lights, and regions the shadow map already shadowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactShadowConfig {
    /// Whether the contact-shadow raymarch executes each frame.
    pub enabled: bool,
    /// Ray length toward the light in world units (default `0.4`).
    pub max_distance: f32,
    /// Assumed occluder depth thickness in world units (default `0.15`).
    pub thickness: f32,
    /// Shadow darkening strength in `0.0..=1.0` (default `0.8`).
    pub intensity: f32,
    /// Raymarch step count, clamped to `1..=`[`MAX_CONTACT_SHADOW_STEPS`] (default `16`).
    pub steps: u32,
}

impl Default for ContactShadowConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ContactShadowConfig {
    /// Enabled contact shadows with the default ray length, thickness, and intensity.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            max_distance: 0.4,
            thickness: 0.15,
            intensity: 0.8,
            steps: 16,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables contact shadows.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the ray length toward the light in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the assumed occluder thickness in world units.
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    /// Sets the shadow darkening strength (clamped to `0.0..=1.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the raymarch step count.
    #[inline]
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Whether the pass would darken anything.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.intensity > 0.0 && self.max_distance > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct OcclusionUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `xyz` = view-space unit direction toward the light, `w` = contact shadows enabled.
    light_dir: [f32; 4],
    /// `[max_distance, thickness, intensity, ao_enabled]`.
    params: [f32; 4],
    /// `[steps, multi_bounce_ao, vbgi_active, vbgi_gi_intensity]`.
    params2: [f32; 4],
    /// `[vbgi_half_res, inv_depth_sigma, 0.0, 0.0]`.
    params3: [f32; 4],
}

#[derive(Debug)]
struct OcclusionPipeline {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

/// Lazy contact-shadow + ambient-occlusion fold stage writing a full-resolution HDR color target.
#[derive(Debug)]
pub(super) struct OcclusionStage {
    ubo: wgpu::Buffer,
    pipeline: Option<OcclusionPipeline>,
    out: Option<Attachment>,
    bind_group: Option<wgpu::BindGroup>,
}

impl OcclusionStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<OcclusionUniforms>(device, "relic-occlusion-ub"),
            pipeline: None,
            out: None,
            bind_group: None,
        }
    }

    /// Allocates the output target and bind group, returning the stage's output color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        ao: &wgpu::TextureView,
        ao_norm: &wgpu::TextureView,
    ) -> wgpu::TextureView {
        if self
            .pipeline
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipeline = Some(Self::build_pipeline(cx.device, cx.msaa, cx.hdr_format));
            self.bind_group = None;
        }
        if cx.rebuild {
            self.bind_group = None;
        }
        let out = self.out.get_or_insert_with(|| {
            Attachment::new(
                cx.device,
                "relic-occlusion-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            )
        });
        if self.bind_group.is_none()
            && let Some(pipe) = &self.pipeline
        {
            self.bind_group = Some(cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-occlusion-bg"),
                layout: &pipe.bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, color),
                    view_entry(3, ao),
                    sampler_bind(4, cx.sampler),
                    view_entry(5, ao_norm),
                ],
            }));
        }
        out.view.clone()
    }

    /// Records the occlusion pass. `light_dir_world` is the unit direction toward the key light;
    /// `None` disables the contact raymarch while still folding ambient occlusion / VBGI.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
        cfg: &ContactShadowConfig,
        light_dir_world: Option<Vec3>,
        ao_enabled: bool,
        ssao: &SsaoConfig,
    ) {
        let (Some(pipe), Some(out), Some(bind_group)) =
            (&self.pipeline, &self.out, &self.bind_group)
        else {
            return;
        };
        let proj = cx.camera.proj_matrix();
        let light_view = light_dir_world
            .map(|d| {
                cx.camera
                    .view_matrix()
                    .transform_vector3(d)
                    .normalize_or_zero()
            })
            .filter(|d| cfg.active() && *d != Vec3::ZERO);
        let dir = light_view.unwrap_or(Vec3::Y);
        let vbgi_on = ao_enabled && ssao.vbgi;
        let inv_sigma = 1.0 / (ssao.radius.max(0.01) * 0.15).max(0.025);
        let uniforms = OcclusionUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            viewport: cx.viewport(),
            light_dir: [
                dir.x,
                dir.y,
                dir.z,
                if light_view.is_some() { 1.0 } else { 0.0 },
            ],
            params: [
                cfg.max_distance.max(1e-3),
                cfg.thickness.max(1e-3),
                cfg.intensity.clamp(0.0, 1.0),
                if ao_enabled { 1.0 } else { 0.0 },
            ],
            params2: [
                cfg.steps.clamp(1, MAX_CONTACT_SHADOW_STEPS) as f32,
                if ao_enabled && ssao.multi_bounce {
                    1.0
                } else {
                    0.0
                },
                if vbgi_on { 1.0 } else { 0.0 },
                if vbgi_on {
                    ssao.gi_intensity.max(0.0)
                } else {
                    0.0
                },
            ],
            params3: [
                if ao_enabled && ssao.is_downsampled() {
                    1.0
                } else {
                    0.0
                },
                inv_sigma,
                0.0,
                0.0,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        fullscreen_pass(
            encoder,
            "relic-occlusion-pass",
            &out.view,
            &pipe.pipeline,
            bind_group,
            cx.timestamps("contact shadows"),
        );
    }

    /// Frees the screen-sized output target (the compiled pipeline stays warm).
    pub(super) fn release(&mut self) {
        self.out = None;
        self.bind_group = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.out.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.out.as_ref().map_or(0, Attachment::bytes)
    }

    fn build_pipeline(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> OcclusionPipeline {
        let body = format!("{MULTI_BOUNCE_AO_WGSL}\n{VBGI_RECEIVER_WGSL}\n{OCCLUSION_BODY_WGSL}");
        let shader = fullscreen_shader(device, "relic-occlusion-shader", Some(msaa), &body);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-occlusion-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
                sampled_texture_entry(5),
            ],
        });
        let pipeline = fullscreen_pipeline(
            device,
            "relic-occlusion-pipeline",
            &bgl,
            &shader,
            "fs_occlusion",
            hdr_format,
        );
        OcclusionPipeline {
            msaa,
            hdr_format,
            bgl,
            pipeline,
        }
    }
}

const OCCLUSION_BODY_WGSL: &str = r#"
struct OcclusionUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    light_dir: vec4<f32>,
    params: vec4<f32>,
    params2: vec4<f32>,
    params3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OcclusionUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var ao_norm_tex: texture_2d<f32>;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn view_pos(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let uv = px_to_uv(px);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

fn fast_view_z_occ(depth: f32) -> f32 {
    let vz = depth * u.inv_proj[2].z + u.inv_proj[3].z;
    let vw = depth * u.inv_proj[2].w + u.inv_proj[3].w;
    return vz / max(vw, 1e-6);
}

fn view_z_occ(px: vec2<i32>, depth: f32) -> f32 {
    let oblique = (abs(u.inv_proj[0].z) + abs(u.inv_proj[1].z) + abs(u.inv_proj[0].w) + abs(u.inv_proj[1].w)) > 1e-7;
    if !oblique {
        return fast_view_z_occ(depth);
    }
    let uv = px_to_uv(px);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

// Fraction of key light blocked by nearby screen-space occluders along the ray toward the light.
fn contact_shadow(px: vec2<i32>, d_c: f32) -> f32 {
    let p_c = view_pos(px, d_c);

    // Geometric normal from minimum-depth-delta neighbors (never straddles a silhouette).
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_px(px + vec2<i32>( 0,  1));
    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);
    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let p_x = view_pos(select(px_l, px_r, use_r), select(d_l, d_r, use_r));
    let p_y = view_pos(select(px_d, px_u, use_u), select(d_d, d_u, use_u));
    let dp_dx = select(p_c - p_x, p_x - p_c, use_r);
    let dp_dy = select(p_c - p_y, p_y - p_c, use_u);
    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-14 {
        return 0.0;
    }
    let n = raw_n * inverseSqrt(n_len2);

    let l = u.light_dir.xyz;
    let ndl = dot(n, l);
    if ndl <= 0.0 {
        // Faces away from the light: already unlit by the surface shader.
        return 0.0;
    }

    let max_dist = u.params.x;
    let thickness = u.params.y;
    let steps = u32(clamp(u.params2.x, 1.0, 64.0));
    let step_len = max_dist / f32(steps);

    // View-space footprint of one pixel at this depth keeps the bias scale-free.
    let is_persp = u.proj[3][3] < 0.5;
    let px_size = select(1.0, abs(p_c.z), is_persp) * 2.0 / (abs(u.proj[1][1]) * u.viewport.y);
    let origin = p_c + n * (px_size * 1.5);
    let min_delta = px_size * 0.5;

    let ign = fract(52.9829189 * fract(0.06711056 * f32(px.x) + 0.00583715 * f32(px.y)));

    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let t = (f32(i) + 0.25 + ign * 0.75) * step_len;
        let s = origin + l * t;
        let clip = u.proj * vec4<f32>(s, 1.0);
        if clip.w <= 1e-5 {
            break;
        }
        let ndc = clip.xyz / clip.w;
        let s_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0 {
            break;
        }
        let s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
        let s_depth = load_depth(s_px);
        if s_depth >= 0.99999 {
            continue;
        }
        // View-space z is negative in front of the camera: a larger z is closer to the viewer.
        let delta = view_z_occ(s_px, s_depth) - s.z;
        if delta > min_delta && delta < thickness {
            let reach = t / max_dist;
            return (1.0 - reach * reach) * smoothstep(0.0, 0.15, ndl);
        }
    }
    return 0.0;
}

fn unpack_ao_depth_occ(texel: vec4<f32>) -> f32 {
    let channels = vec3<u32>(texel.gba * 255.0 + vec3<f32>(0.5));
    return f32((channels.x << 16u) | (channels.y << 8u) | channels.z) / 16777216.0;
}

fn bilateral_upsample_ao_occ(uv: vec2<f32>, px: vec2<i32>, d_full: f32) -> f32 {
    let z_full = view_z_occ(px, d_full);
    let ao_dims = max(vec2<i32>(textureDimensions(ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims - vec2<i32>(1);
    let f = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let inv_sigma = min(u.params3.y, 1.0 / max(0.025 * abs(z_full), 1e-4));

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var oy: i32 = 0; oy <= 1; oy = oy + 1) {
        let wy = select(1.0 - frac.y, frac.y, oy == 1);
        for (var ox: i32 = 0; ox <= 1; ox = ox + 1) {
            let wx = select(1.0 - frac.x, frac.x, ox == 1);
            let p = clamp(base + vec2<i32>(ox, oy), vec2<i32>(0), max_ao);
            let d_ao = unpack_ao_depth_occ(textureLoad(ao_norm_tex, p, 0));
            if d_ao < 0.99999 {
                let z_ao = view_z_occ(px, d_ao);
                let w = wx * wy * exp(-abs(z_ao - z_full) * inv_sigma);
                sum_ao += textureLoad(ao_tex, p, 0).r * w;
                sum_w += w;
            }
        }
    }
    if sum_w > 1e-5 {
        return sum_ao / sum_w;
    }
    return textureSampleLevel(ao_tex, lin_sampler, uv, 0.0).r;
}

fn bilateral_vbgi_tap_weight(
    nd: vec4<f32>,
    z_full: f32,
    inv_sigma: f32,
    n_ref: vec3<f32>,
    has_ref: bool,
    bilin_w: f32,
) -> f32 {
    if nd.w >= -1e-4 {
        return 0.0;
    }
    var w_norm = 1.0;
    if has_ref {
        let d_n = clamp(dot(nd.xyz, n_ref), 0.0, 1.0);
        let d_n2 = d_n * d_n;
        w_norm = d_n2 * d_n2;
    }
    return bilin_w * exp(-abs(nd.w - z_full) * inv_sigma) * w_norm;
}

fn bilateral_upsample_vbgi_occ(uv: vec2<f32>, px: vec2<i32>, d_full: f32) -> vec4<f32> {
    let z_full = view_z_occ(px, d_full);
    let ao_dims = max(vec2<i32>(textureDimensions(ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims - vec2<i32>(1);
    let f = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let inv_sigma = min(u.params3.y, 1.0 / max(0.025 * abs(z_full), 1e-4));

    let p00 = clamp(base, vec2<i32>(0), max_ao);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_ao);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_ao);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_ao);

    // `ao_norm_tex` already stores unit-length `view_normal.xyz` and linear `view_z` in `.w`.
    let nd00 = textureLoad(ao_norm_tex, p00, 0);
    let nd10 = textureLoad(ao_norm_tex, p10, 0);
    let nd01 = textureLoad(ao_norm_tex, p01, 0);
    let nd11 = textureLoad(ao_norm_tex, p11, 0);

    var best_dz = 1e9;
    var n_ref = vec3<f32>(0.0, 0.0, 1.0);
    var has_ref = false;
    if nd00.w < -1e-4 {
        best_dz = abs(nd00.w - z_full);
        n_ref = nd00.xyz;
        has_ref = true;
    }
    if nd10.w < -1e-4 {
        let dz = abs(nd10.w - z_full);
        if dz < best_dz {
            best_dz = dz;
            n_ref = nd10.xyz;
            has_ref = true;
        }
    }
    if nd01.w < -1e-4 {
        let dz = abs(nd01.w - z_full);
        if dz < best_dz {
            best_dz = dz;
            n_ref = nd01.xyz;
            has_ref = true;
        }
    }
    if nd11.w < -1e-4 {
        let dz = abs(nd11.w - z_full);
        if dz < best_dz {
            n_ref = nd11.xyz;
            has_ref = true;
        }
    }

    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let w00 = bilateral_vbgi_tap_weight(nd00, z_full, inv_sigma, n_ref, has_ref, wx0 * wy0);
    let w10 = bilateral_vbgi_tap_weight(nd10, z_full, inv_sigma, n_ref, has_ref, frac.x * wy0);
    let w01 = bilateral_vbgi_tap_weight(nd01, z_full, inv_sigma, n_ref, has_ref, wx0 * frac.y);
    let w11 = bilateral_vbgi_tap_weight(nd11, z_full, inv_sigma, n_ref, has_ref, frac.x * frac.y);

    var sum_val = vec4<f32>(0.0);
    if w00 > 0.0 { sum_val += textureLoad(ao_tex, p00, 0) * w00; }
    if w10 > 0.0 { sum_val += textureLoad(ao_tex, p10, 0) * w10; }
    if w01 > 0.0 { sum_val += textureLoad(ao_tex, p01, 0) * w01; }
    if w11 > 0.0 { sum_val += textureLoad(ao_tex, p11, 0) * w11; }
    let sum_w = w00 + w10 + w01 + w11;
    if sum_w > 1e-5 {
        return sum_val / sum_w;
    }
    return textureSampleLevel(ao_tex, lin_sampler, uv, 0.0);
}

@fragment
fn fs_occlusion(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.position.xy));
    let color = textureLoad(color_tex, px, 0);
    let rgb = max(color.rgb, vec3<f32>(0.0));

    var visibility = vec3<f32>(1.0);
    var gi_bounce = vec3<f32>(0.0);
    let d_c = load_depth(px);
    if d_c < 0.99999 {
        if u.params.w > 0.5 {
            if u.params2.z > 0.5 {
                var vbgi_val: vec4<f32>;
                if u.params3.x > 0.5 {
                    vbgi_val = bilateral_upsample_vbgi_occ(in.uv, px, d_c);
                } else {
                    vbgi_val = textureSampleLevel(ao_tex, lin_sampler, in.uv, 0.0);
                }
                let ao_val = clamp(vbgi_val.a, 0.0, 1.0);
                let gi_rgb = max(vbgi_val.rgb, vec3<f32>(0.0));
                if u.params2.y > 0.5 {
                    visibility = multi_bounce_ao(ao_val, estimate_hdr_albedo(rgb));
                } else {
                    visibility = vec3<f32>(ao_val);
                }
                gi_bounce = vbgi_receiver_albedo(rgb) * gi_rgb * max(u.params2.w, 0.0);
            } else {
                var ao: f32;
                if u.params3.x > 0.5 {
                    ao = bilateral_upsample_ao_occ(in.uv, px, d_c);
                } else {
                    ao = textureSampleLevel(ao_tex, lin_sampler, in.uv, 0.0).r;
                }
                if u.params2.y > 0.5 {
                    visibility = multi_bounce_ao(ao, estimate_hdr_albedo(rgb));
                } else {
                    visibility = vec3<f32>(ao);
                }
            }
        }
        if u.light_dir.w > 0.5 {
            visibility = visibility * (1.0 - u.params.z * contact_shadow(px, d_c));
        }
    }

    // Shield self-luminous HDR emissive pixels from occlusion darkening.
    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);
    return vec4<f32>(rgb * mix(visibility, vec3<f32>(1.0), shield) + gi_bounce, color.a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occlusion_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<OcclusionUniforms>(), 208);
        assert_eq!(std::mem::size_of::<OcclusionUniforms>() % 16, 0);
    }

    #[test]
    fn disabled_or_zero_strength_contact_shadows_are_inactive() {
        assert!(ContactShadowConfig::new().active());
        assert!(!ContactShadowConfig::disabled().active());
        assert!(!ContactShadowConfig::new().with_intensity(0.0).active());
        assert!(!ContactShadowConfig::new().with_max_distance(0.0).active());
    }
}
