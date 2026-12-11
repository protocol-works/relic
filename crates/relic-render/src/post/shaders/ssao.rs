//! WGSL for the SSAO stage of [`crate::post::EffectComposer`]: the occlusion pass, its
//! depth-aware blur, and the texel packing they share.

pub(in crate::post) const SSAO_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

pub(in crate::post) const SSAO_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

/// Format of the unblurred SSAO target: occlusion in red, and the depth the occlusion was
/// computed at in the other three channels, so the blur reads both from one texel.
pub(in crate::post) const AO_RAW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Packs a depth beside the occlusion in an [`AO_RAW_FORMAT`] texel, and reads it back.
macro_rules! ao_depth_pack_wgsl {
    () => {
        r#"
// Occlusion with a depth packed into 24 bits across the green, blue and alpha channels.
// Depths from 0.5 up are multiples of 2^-24 in `f32`, so all but the nearest sliver of the view
// volume is stored exactly. A depth of 1 is stored as the largest value below it, which the
// blur still reads as sky.
fn ao_with_depth(ao: f32, depth: f32) -> vec4<f32> {
    let bits = min(u32(clamp(depth, 0.0, 1.0) * 16777216.0), 16777215u);
    let channels = vec3<u32>(bits >> 16u, (bits >> 8u) & 255u, bits & 255u);
    return vec4<f32>(ao, vec3<f32>(channels) / 255.0);
}

// The depth packed beside the occlusion by the SSAO pass.
fn unpack_depth(texel: vec4<f32>) -> f32 {
    let channels = vec3<u32>(texel.gba * 255.0 + vec3<f32>(0.5));
    return f32((channels.x << 16u) | (channels.y << 8u) | channels.z) / 16777216.0;
}
"#
    };
}

pub(in crate::post) const SSAO_BODY_WGSL: &str = concat!(
    ao_depth_pack_wgsl!(),
    r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;

const KERNEL: array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3<f32>( 0.038,  0.022, 0.125),
    vec3<f32>(-0.062,  0.048, 0.140),
    vec3<f32>( 0.045, -0.095, 0.165),
    vec3<f32>(-0.125, -0.055, 0.185),
    vec3<f32>( 0.165,  0.092, 0.210),
    vec3<f32>(-0.088,  0.205, 0.235),
    vec3<f32>(-0.245,  0.042, 0.260),
    vec3<f32>( 0.195, -0.210, 0.280),
    vec3<f32>( 0.055,  0.345, 0.310),
    vec3<f32>(-0.315, -0.225, 0.340),
    vec3<f32>( 0.415,  0.085, 0.370),
    vec3<f32>(-0.165,  0.465, 0.405),
    vec3<f32>( 0.355, -0.440, 0.440),
    vec3<f32>(-0.560,  0.145, 0.480),
    vec3<f32>( 0.220,  0.640, 0.540),
    vec3<f32>(-0.460, -0.590, 0.620),
);

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

fn reconstruct_view_z_uv(uv: vec2<f32>, depth: f32) -> f32 {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let ao_px = vec2<i32>(in.position.xy);
    let px = clamp_px(vec2<i32>(in.uv * u.viewport.xy));
    let d_c = load_depth(px);

    // The depth the blur weighs this texel by: that of the scene pixel under the texel centre.
    // This target is half the scene's size, rounded up.
    let ao_dims = max((vec2<i32>(u.viewport.xy) + vec2<i32>(1)) / 2, vec2<i32>(1));
    let ao_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * (vec2<f32>(1.0) / vec2<f32>(ao_dims));
    let blur_px = clamp_px(vec2<i32>(ao_uv * u.viewport.xy));
    var d_blur = d_c;
    if any(blur_px != px) {
        d_blur = load_depth(blur_px);
    }
    if d_c >= 0.99999 {
        return ao_with_depth(1.0, d_blur);
    }

    let p_c = reconstruct_view_pos(px_to_uv(px), d_c);

    // Reconstruct view-space normal using minimum-depth-delta neighbors so silhouettes
    // never pick background depth jumps and never produce dark halo outlines.
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_px(px + vec2<i32>( 0,  1));

    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);

    let p_l = reconstruct_view_pos(px_to_uv(px_l), d_l);
    let p_r = reconstruct_view_pos(px_to_uv(px_r), d_r);
    let p_u = reconstruct_view_pos(px_to_uv(px_u), d_u);
    let p_d = reconstruct_view_pos(px_to_uv(px_d), d_d);

    let dp_dx = select(p_c - p_l, p_r - p_c, abs(d_r - d_c) < abs(d_c - d_l));
    // Note: `px_u` (`y - 1`) is HIGHER on screen (+Y in view space); `px_d` (`y + 1`) is LOWER (-Y).
    let dp_dy = select(p_c - p_d, p_u - p_c, abs(d_u - d_c) < abs(d_c - d_d));

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        return ao_with_depth(1.0, d_blur);
    }
    let n = raw_n * inverseSqrt(n_len2);

    // Deterministic per-pixel Interleaved Gradient Noise (IGN) tangent-plane rotation.
    let ign = fract(52.9829189 * fract(0.06711056 * f32(ao_px.x) + 0.00583715 * f32(ao_px.y)));
    let angle = ign * 6.2831853;
    let ca = cos(angle);
    let sa = sin(angle);

    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.z) > 0.9);
    let t0 = normalize(cross(ref_up, n));
    let b0 = cross(n, t0);
    let tangent = t0 * ca + b0 * sa;
    let bitangent = -t0 * sa + b0 * ca;

    let radius = max(u.params.x, 0.01);
    let bias = max(u.params.y, 0.0);
    let intensity = max(u.params.z, 0.0);

    var occlusion = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let k = KERNEL[i];
        let sample_pos = p_c + (tangent * k.x + bitangent * k.y + n * k.z) * radius;
        let clip = u.proj * vec4<f32>(sample_pos, 1.0);
        if clip.w > 1e-5 {
            let ndc = clip.xyz / clip.w;
            let s_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if s_uv.x >= 0.0 && s_uv.x <= 1.0 && s_uv.y >= 0.0 && s_uv.y <= 1.0 {
                let s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
                let s_depth = load_depth(s_px);
                if s_depth < 0.99999 {
                    let actual_z = reconstruct_view_z_uv(px_to_uv(s_px), s_depth);
                    let dist = abs(p_c.z - actual_z);
                    let range_check = smoothstep(0.0, 1.0, radius / max(dist, 1e-4));
                    if actual_z >= sample_pos.z + bias {
                        occlusion += range_check;
                    }
                }
            }
        }
    }

    let ao = clamp(1.0 - (occlusion / 16.0) * intensity, 0.0, 1.0);
    return ao_with_depth(ao, d_blur);
}
"#
);

pub(in crate::post) const SSAO_BLUR_BODY_WGSL: &str = concat!(
    ao_depth_pack_wgsl!(),
    r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var ao_raw_tex: texture_2d<f32>;

const SPATIAL_1D: array<f32, 3> = array<f32, 3>(1.0, 0.67032, 0.20190);

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn reconstruct_view_z(px: vec2<i32>, depth: f32) -> f32 {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}

@fragment
fn fs_ssao_blur(in: FsOut) -> @location(0) vec4<f32> {
    let ao_dims = max(vec2<i32>(textureDimensions(ao_raw_tex)), vec2<i32>(1));
    let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
    let max_ao_px = ao_dims - vec2<i32>(1);
    let ao_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_ao_px);

    let c_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
    let c_depth_px = clamp_px(vec2<i32>(c_uv * u.viewport.xy));
    let d_c = unpack_depth(textureLoad(ao_raw_tex, ao_px, 0));
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    let z_c = reconstruct_view_z(c_depth_px, d_c);
    let inv_depth_sigma = 1.0 / max(u.params.x * 0.15, 0.025);

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let wy = SPATIAL_1D[abs(dy)];
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let tap_ao_px = clamp(ao_px + vec2<i32>(dx, dy), vec2<i32>(0), max_ao_px);
            let tap_uv = (vec2<f32>(tap_ao_px) + vec2<f32>(0.5)) * inv_ao_dims;
            let tap_depth_px = clamp_px(vec2<i32>(tap_uv * u.viewport.xy));
            let tap = textureLoad(ao_raw_tex, tap_ao_px, 0);
            let tap_d = unpack_depth(tap);
            if tap_d < 0.99999 {
                let tap_ao = tap.r;
                let tap_z = reconstruct_view_z(tap_depth_px, tap_d);
                let w_spatial = SPATIAL_1D[abs(dx)] * wy;
                let w_depth = exp(-abs(tap_z - z_c) * inv_depth_sigma);
                let w = w_spatial * w_depth;
                sum_ao += tap_ao * w;
                sum_w += w;
            }
        }
    }

    let blurred = select(1.0, sum_ao / sum_w, sum_w > 1e-5);
    return vec4<f32>(blurred, 0.0, 0.0, 1.0);
}
"#
);

#[cfg(test)]
mod tests {
    use super::super::FULLSCREEN_VS_WGSL;
    use super::AO_RAW_FORMAT;
    use crate::post::{create_2d_attachment, create_fullscreen_pipeline};
    use crate::texture::sampled_texture_entry;
    use crate::{GpuContext, OffscreenTarget, TargetFormats};

    /// One depth per pixel: every row walks a different part of the range in steps of 2^-24,
    /// the spacing of `f32` depths from 0.5 up. Row 0 ends on the far plane.
    const TEST_WGSL: &str = r#"
fn depth_at(px: vec2<i32>) -> f32 {
    let step = f32(px.x) / 16777216.0;
    if px.y == 0 {
        return 1.0 - step;
    }
    if px.y == 1 {
        return 0.5 + step;
    }
    if px.y == 2 {
        return 0.75 + step * 4096.0;
    }
    return 0.99998 + step;
}

@fragment
fn fs_pack(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    return ao_with_depth(f32(px.x) / 255.0, depth_at(px));
}

@group(0) @binding(0) var packed_tex: texture_2d<f32>;

@fragment
fn fs_check(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let texel = textureLoad(packed_tex, px, 0);
    let depth = depth_at(px);
    let stored = unpack_depth(texel);
    // The far plane has no exact slot; it must still read as sky.
    let depth_ok = stored == depth || (depth == 1.0 && stored >= 0.99999);
    let ao_ok = abs(texel.r - f32(px.x) / 255.0) < 0.002;
    return vec4<f32>(f32(depth_ok), f32(ao_ok), 0.0, 1.0);
}
"#;

    #[test]
    fn a_depth_packed_beside_the_occlusion_reads_back_exactly() {
        // The blur weighs each occlusion texel by the depth stored next to it. Any error there
        // changes the blur, most of all at distance, where depths crowd together below 1.
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (256_u32, 4_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let (_packed_tex, packed_view) =
            create_2d_attachment(&gpu.device, "test-packed", w, h, AO_RAW_FORMAT);

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-ao-depth-pack"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{FULLSCREEN_VS_WGSL}\n{}\n{TEST_WGSL}",
                        ao_depth_pack_wgsl!()
                    )
                    .into(),
                ),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test-check-bgl"),
                entries: &[sampled_texture_entry(0)],
            });
        let layout = |bind_group_layouts: &[Option<&wgpu::BindGroupLayout>]| {
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("test-pl"),
                    bind_group_layouts,
                    immediate_size: 0,
                })
        };
        let pack = create_fullscreen_pipeline(
            &gpu.device,
            "test-pack",
            &layout(&[Some(&bgl)]),
            &shader,
            "fs_pack",
            AO_RAW_FORMAT,
            None,
        );
        let check = create_fullscreen_pipeline(
            &gpu.device,
            "test-check",
            &layout(&[Some(&bgl)]),
            &shader,
            "fs_check",
            target.formats().color,
            None,
        );
        let bind_group = |view: &wgpu::TextureView| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            })
        };
        // The pack pass reads nothing; it is bound to a second texture only to satisfy the layout.
        let (_unused_tex, unused_view) =
            create_2d_attachment(&gpu.device, "test-unused", 1, 1, AO_RAW_FORMAT);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for (pipeline, dst, src) in [
            (&pack, &packed_view, &unused_view),
            (&check, target.resolve_view(), &packed_view),
        ] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group(src), &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            assert_eq!(px[0], 255, "depth at ({x}, {y}) did not read back exactly");
            assert_eq!(px[1], 255, "occlusion at ({x}, {y}) was disturbed");
        }
    }
}
