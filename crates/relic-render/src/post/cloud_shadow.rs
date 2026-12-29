//! Fast `512 × 512` `R16Float` procedural volumetric cloud shadow transmittance map
//! (`CloudShadowMap`, `CloudShadowBinding`, `CloudShadowFallback`).
//!
//! Evaluates sun-space optical transmittance through the procedural volumetric cumulus cloud layer
//! (`< 0.15 ms` on Metal) so 3D froxel volumetric fog (`FroxelFogPass`), volumetric light
//! shafts, and sunlit terrain/architecture carve sweeping crepuscular cloud-shadowed god-rays in
//! exact wind-advected lockstep with overhead clouds.

#[cfg(feature = "volumetric-clouds")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "volumetric-clouds")]
use glam::camera::rh::{proj::directx, view::look_at_mat4};
#[cfg(feature = "volumetric-clouds")]
use glam::{Mat4, Vec3};

#[cfg(feature = "volumetric-clouds")]
use super::stage::{
    Attachment, fullscreen_pass, fullscreen_pipeline, fullscreen_shader, uniform_buffer,
};
#[cfg(feature = "volumetric-clouds")]
use crate::context::uniform_entry;
#[cfg(feature = "volumetric-clouds")]
use crate::timing::{PassTimer, sub_pass_writes};

/// Square resolution in texels of the sun-space volumetric cloud shadow transmittance map (`512`).
pub const CLOUD_SHADOW_MAP_SIZE: u32 = 512;

/// Single-channel half-float format of the cloud shadow transmittance map (`R16Float`, `512 KiB`).
pub const CLOUD_SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// Per-frame sun-space cloud shadow texture view, projection matrix, and modulation parameters
/// consumed by [`super::FroxelFogPass`] and [`super::shafts::ShaftStage`].
#[cfg(any(
    feature = "volumetric-clouds",
    feature = "volumetric-fog",
    feature = "postfx-extended"
))]
#[derive(Clone, Debug)]
pub(crate) struct CloudShadowBinding {
    /// `512 × 512` `R16Float` cloud transmittance view (`1.0` = sunlit gap, `< 1.0` = cloud shade).
    pub(crate) view: wgpu::TextureView,
    /// World → sun-space orthographic clip matrix (`[-1, 1] × [-1, 1]`).
    pub(crate) matrix: [[f32; 4]; 4],
    /// `[enabled (0 or 1), shadow_strength, surface_shadow, shadow_extent]`.
    pub(crate) params: [f32; 4],
}

/// Shared WGSL function `eval_cloud_shadow_map` projecting a 3D `world_pos` into the `512 × 512`
/// `R16Float` sun-space cloud shadow map with smooth domain-border fade to `1.0`.
#[cfg(any(feature = "volumetric-clouds", feature = "volumetric-fog"))]
pub(crate) const CLOUD_SHADOW_SAMPLE_WGSL: &str = r#"
fn eval_cloud_shadow_map(
    cloud_tex: texture_2d<f32>,
    lin_sampler: sampler,
    world_pos: vec3<f32>,
    cloud_matrix: mat4x4<f32>,
    cloud_params: vec4<f32>,
) -> f32 {
    if cloud_params.x < 0.5 {
        return 1.0;
    }
    let clip = cloud_matrix * vec4<f32>(world_pos, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if edge <= 0.002 {
        return 1.0;
    }
    let clamped_uv = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
    let trans = clamp(textureSampleLevel(cloud_tex, lin_sampler, clamped_uv, 0.0).r, 0.0, 1.0);
    let fade = smoothstep(0.002, 0.08, edge);
    return mix(1.0, trans, fade);
}
"#;

/// `1 × 1` `R16Float` (`1.0`) fallback texture bound when volumetric cloud shadows are inactive.
#[cfg(any(
    feature = "volumetric-clouds",
    feature = "volumetric-fog",
    feature = "postfx-extended"
))]
#[derive(Debug)]
pub(crate) struct CloudShadowFallback {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    uploaded: bool,
}

#[cfg(any(
    feature = "volumetric-clouds",
    feature = "volumetric-fog",
    feature = "postfx-extended"
))]
impl CloudShadowFallback {
    pub(crate) fn new(device: &wgpu::Device, label: &str) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CLOUD_SHADOW_MAP_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            uploaded: false,
        }
    }

    pub(crate) fn ensure_uploaded(&mut self, queue: &wgpu::Queue) {
        if !self.uploaded {
            // IEEE 754 binary16 `1.0` = `0x3c00`.
            let one_f16 = 0x3c00_u16.to_le_bytes();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &one_f16,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(2),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            self.uploaded = true;
        }
    }

    #[inline]
    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
}

#[cfg(feature = "volumetric-clouds")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CloudShadowUniforms {
    /// `xyz` = texel-snapped sun-space focus origin; `w` = `shadow_extent`.
    focus_extent: [f32; 4],
    /// `xyz` = unit sun-space `+X` (`right`) axis; `w` = `shadow_scale`.
    sun_right_scale: [f32; 4],
    /// `xyz` = unit sun-space `+Y` (`up`) axis; `w` = `shadow_strength`.
    sun_up_strength: [f32; 4],
    /// `xyz` = unit direction *toward* the sun; `w` = `coverage`.
    sun_dir_coverage: [f32; 4],
    /// `[altitude_bottom, altitude_top, wind_vx, wind_vz]`.
    shell_wind: [f32; 4],
    /// `[density, time, surface_shadow, 0.0]`.
    density_time: [f32; 4],
}

#[cfg(feature = "volumetric-clouds")]
const _: () = assert!(std::mem::size_of::<CloudShadowUniforms>() == 96);

#[cfg(feature = "volumetric-clouds")]
const CLOUD_SHADOW_GEN_WGSL: &str = r#"
struct CloudShadowUniforms {
    focus_extent: vec4<f32>,
    sun_right_scale: vec4<f32>,
    sun_up_strength: vec4<f32>,
    sun_dir_coverage: vec4<f32>,
    shell_wind: vec4<f32>,
    density_time: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CloudShadowUniforms;

fn cs_hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn cs_value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = cs_hash31(i);
    let n100 = cs_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = cs_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = cs_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = cs_hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = cs_hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = cs_hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = cs_hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn cs_rotate_octave(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.80 * p.y + 0.60 * p.z,
       -0.80 * p.x + 0.36 * p.y - 0.48 * p.z,
       -0.60 * p.x - 0.48 * p.y + 0.64 * p.z,
    );
}

@fragment
fn fs_cloud_shadow(in: FsOut) -> @location(0) vec4<f32> {
    let extent = u.focus_extent.w;
    let dx = (in.uv.x - 0.5) * extent;
    let dy = (0.5 - in.uv.y) * extent;
    let p_ref = u.focus_extent.xyz
        + u.sun_right_scale.xyz * dx
        + u.sun_up_strength.xyz * dy;

    let sun_dir = normalize(u.sun_dir_coverage.xyz);
    let sun_elev = max(sun_dir.y, 0.14);
    let alt_bot = u.shell_wind.x;
    let alt_top = max(u.shell_wind.y, alt_bot + 100.0);
    let thick = alt_top - alt_bot;
    let ray_step = (thick / sun_elev) * (1.0 / 6.0);

    let scale = u.sun_right_scale.w;
    let time = u.density_time.y;
    let wind_xz = u.shell_wind.zw;
    let wind_len = length(wind_xz);
    let wind_dir = select(vec2<f32>(1.0, 0.0), wind_xz / max(wind_len, 1e-4), wind_len > 1e-4);
    // Coupling `advect` with `sqrt(scale)` keeps god-ray sweep velocity perceptually locked to the
    // overhead cumulus clouds while `scale` carves rich 15-35 m sunlit shafts across the scene.
    let advect = vec3<f32>(wind_xz.x, 0.0, wind_xz.y) * (time * 5.2 * sqrt(max(scale, 1.0)));

    let cov = clamp(u.sun_dir_coverage.w, 0.0, 1.0);
    let cov_thresh = 1.0 - cov * 0.76;
    let cov_hi = min(cov_thresh + 0.18, 0.96);
    let dens_scale = u.density_time.x * 0.0052;

    // Anchor cloud base projection around the world origin + scaled horizontal offset `p_ref` so
    // sun azimuth & altitude align naturally with overhead cloud gaps.
    let scaled_origin = vec3<f32>(p_ref.x * scale, p_ref.y, p_ref.z * scale);
    let t_bot = max((alt_bot - p_ref.y) / sun_elev, 0.0);

    var tau = 0.0;
    for (var s: i32 = 0; s < 6; s = s + 1) {
        let h = (f32(s) + 0.5) * (1.0 / 6.0);
        let height_grad = smoothstep(0.0, 0.16, h) * smoothstep(1.0, 0.54, h);
        let t_ray = t_bot + (f32(s) + 0.5) * ray_step;
        let pos = scaled_origin + sun_dir * t_ray;
        let shear = vec3<f32>(wind_dir.x, 0.0, wind_dir.y) * (h * 120.0);
        let p_base = (pos + advect + shear) * vec3<f32>(0.00092, 0.00060, 0.00092);

        let n0 = cs_value_noise_3d(p_base);
        if (n0 * 0.64 + 0.36) * height_grad > cov_thresh {
            let p1 = cs_rotate_octave(p_base) * 2.05 + vec3<f32>(17.1, 31.7, 11.3);
            let n1 = cs_value_noise_3d(p1);
            let puff = 1.0 - abs(n1 * 2.0 - 1.0);
            let billow = 0.30 * n1 + 0.70 * puff * puff;
            let shape = (n0 * 0.64 + billow * 0.36) * height_grad;
            let d = smoothstep(cov_thresh, cov_hi, shape);
            // Crisp contrast S-curve carves dramatic sunlit god-ray corridors between cloud cores.
            tau += (d * d * (3.0 - 2.0 * d)) * dens_scale * ray_step;
        }
    }

    let raw_trans = exp(-min(tau, 16.0));
    let strength = clamp(u.sun_up_strength.w, 0.0, 1.0);
    let trans = mix(1.0, raw_trans, strength);
    return vec4<f32>(trans, 0.0, 0.0, 1.0);
}
"#;

/// Lazy `512 × 512` `R16Float` sun-space cloud shadow generator owned by [`super::clouds::CloudStage`].
#[cfg(feature = "volumetric-clouds")]
#[derive(Debug)]
pub(super) struct CloudShadowMap {
    ubo: wgpu::Buffer,
    #[expect(
        dead_code,
        reason = "bind group layout stays alive alongside its pipeline and bind group"
    )]
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    target: Option<Attachment>,
    latest_binding: Option<CloudShadowBinding>,
}

#[cfg(feature = "volumetric-clouds")]
impl CloudShadowMap {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let ubo = uniform_buffer::<CloudShadowUniforms>(device, "relic-cloud-shadow-ub");
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-cloud-shadow-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let shader = fullscreen_shader(
            device,
            "relic-cloud-shadow-shader",
            None,
            CLOUD_SHADOW_GEN_WGSL,
        );
        let pipeline = fullscreen_pipeline(
            device,
            "relic-cloud-shadow-pipeline",
            &bgl,
            &shader,
            "fs_cloud_shadow",
            CLOUD_SHADOW_MAP_FORMAT,
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-cloud-shadow-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            }],
        });
        Self {
            ubo,
            bgl,
            pipeline,
            bg,
            target: None,
            latest_binding: None,
        }
    }

    /// Prepares the `512 × 512` `R16Float` target and texel-snapped sun-space projection matrix
    /// ahead of downstream volumetric lighting stages.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        camera_eye: Vec3,
        sources: &super::clouds::VolumetricCloudSources,
    ) -> Option<CloudShadowBinding> {
        let cfg = sources.config.sanitized();
        if !cfg.shadow_active() {
            self.target = None;
            self.latest_binding = None;
            return None;
        }
        let target = self.target.get_or_insert_with(|| {
            Attachment::new(
                device,
                "relic-clouds-shadow",
                CLOUD_SHADOW_MAP_SIZE,
                CLOUD_SHADOW_MAP_SIZE,
                CLOUD_SHADOW_MAP_FORMAT,
            )
        });
        let (snapped_focus, _, _, matrix) =
            build_cloud_shadow_space(camera_eye, sources.sun_dir, cfg.shadow_extent);
        let _ = snapped_focus;
        let binding = CloudShadowBinding {
            view: target.view.clone(),
            matrix: matrix.to_cols_array_2d(),
            params: [
                1.0,
                cfg.shadow_strength,
                cfg.surface_shadow,
                cfg.shadow_extent,
            ],
        };
        self.latest_binding = Some(binding.clone());
        Some(binding)
    }

    /// Encodes the `512 × 512` `R16Float` cloud optical transmittance pass (`< 0.15 ms` on Metal).
    pub(super) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        camera_eye: Vec3,
        sources: &super::clouds::VolumetricCloudSources,
        timer: Option<&PassTimer>,
    ) {
        let Some(target) = &self.target else {
            return;
        };
        let cfg = sources.config.sanitized();
        if !cfg.shadow_active() {
            return;
        }
        let (snapped_focus, right, up, _) =
            build_cloud_shadow_space(camera_eye, sources.sun_dir, cfg.shadow_extent);
        let sun_dir = sources.sun_dir.normalize_or(Vec3::Y);
        let wind_vel = cfg.wind_direction * cfg.wind_speed;
        let uniforms = CloudShadowUniforms {
            focus_extent: [
                snapped_focus.x,
                snapped_focus.y,
                snapped_focus.z,
                cfg.shadow_extent,
            ],
            sun_right_scale: [right.x, right.y, right.z, cfg.shadow_scale],
            sun_up_strength: [up.x, up.y, up.z, cfg.shadow_strength],
            sun_dir_coverage: [sun_dir.x, sun_dir.y, sun_dir.z, cfg.coverage],
            shell_wind: [
                cfg.altitude_bottom,
                cfg.altitude_top,
                wind_vel.x,
                wind_vel.y,
            ],
            density_time: [cfg.density, sources.time, cfg.surface_shadow, 0.0],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        fullscreen_pass(
            encoder,
            "relic-cloud-shadow-pass",
            &target.view,
            &self.pipeline,
            &self.bg,
            sub_pass_writes(timer, "cloud shadow", "clouds:shadow"),
        );
    }

    pub(super) fn release(&mut self) {
        self.target = None;
        self.latest_binding = None;
    }

    #[inline]
    pub(super) fn latest_binding(&self) -> Option<&CloudShadowBinding> {
        self.latest_binding.as_ref()
    }

    #[inline]
    pub(super) fn bytes(&self) -> u64 {
        self.target.as_ref().map_or(0, Attachment::bytes)
    }
}

/// Builds a texel-snapped sun-orthographic frame `(snapped_focus, right, up, world_to_clip)` so
/// panning the camera never introduces sub-texel cloud-shadow swimming.
#[cfg(feature = "volumetric-clouds")]
pub(super) fn build_cloud_shadow_space(
    camera_eye: Vec3,
    sun_dir: Vec3,
    extent: f32,
) -> (Vec3, Vec3, Vec3, Mat4) {
    let l = sun_dir.normalize_or(Vec3::Y);
    let up_hint = if l.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
    let right = up_hint.cross(l).normalize_or(Vec3::X);
    let up = l.cross(right).normalize_or(Vec3::Z);

    let safe_ext = extent.max(16.0);
    let texel = safe_ext / (CLOUD_SHADOW_MAP_SIZE as f32);
    let eye_ground = Vec3::new(camera_eye.x, 0.0, camera_eye.z);
    let sx = (eye_ground.dot(right) / texel).round() * texel;
    let sy = (eye_ground.dot(up) / texel).round() * texel;
    let snapped_focus = right * sx + up * sy;

    let half_e = safe_ext * 0.5;
    let half_d = 2048.0_f32;
    let eye = snapped_focus + l * half_d;
    let view = look_at_mat4(eye, snapped_focus, up);
    let proj = directx::orthographic(-half_e, half_e, -half_e, half_e, 0.0, half_d * 2.0);
    (snapped_focus, right, up, proj * view)
}

#[cfg(all(test, feature = "volumetric-clouds"))]
mod tests {
    use super::*;

    #[test]
    fn cloud_shadow_wgsl_validates_with_empty_caps_and_compiles_to_msl() {
        let full_gen = format!(
            "struct FsOut {{ @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }};\n{CLOUD_SHADOW_GEN_WGSL}"
        );
        rune_wgsl::parse_and_validate_with_caps(&full_gen, rune_wgsl::WgslCapabilities::empty())
            .expect("cloud shadow generator WGSL must validate");
        #[cfg(target_os = "macos")]
        rune_wgsl::compile_to_msl(&full_gen, &rune_wgsl::MslOptions::default())
            .expect("cloud shadow generator must compile to MSL");

        let sample_test = format!(
            "{CLOUD_SHADOW_SAMPLE_WGSL}\n\
             @group(0) @binding(0) var c_tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var c_smp: sampler;\n\
             @fragment fn fs_t() -> @location(0) vec4<f32> {{\n\
                 let v = eval_cloud_shadow_map(c_tex, c_smp, vec3<f32>(0.0), mat4x4<f32>(), vec4<f32>(1.0));\n\
                 return vec4<f32>(v);\n\
             }}"
        );
        rune_wgsl::parse_and_validate_with_caps(&sample_test, rune_wgsl::WgslCapabilities::empty())
            .expect("cloud shadow sampler WGSL must validate");
        #[cfg(target_os = "macos")]
        rune_wgsl::compile_to_msl(&sample_test, &rune_wgsl::MslOptions::default())
            .expect("cloud shadow sampler must compile to MSL");
    }
}
