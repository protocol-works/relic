//! WGSL shaders for [`super::IblCache`], [`super::SkyboxPass`], and
//! [`super::TransmissionGrabChain`].

pub(super) const IBL_BAKE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = TAU * xi.x;
    let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    return vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

fn g_schlick_ibl(ndotv: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn g_smith_ibl(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return g_schlick_ibl(ndotv, roughness) * g_schlick_ibl(ndotl, roughness);
}

fn d_charlie(ndoth: f32, alpha: f32) -> f32 {
    let inv_alpha = 1.0 / max(alpha, 0.002);
    let cos2h = ndoth * ndoth;
    let sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / TAU;
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

@fragment
fn fs_brdf_lut(in: FsOut) -> @location(0) vec4<f32> {
    let ndotv = clamp(in.uv.x, 1e-3, 1.0);
    let roughness = clamp(in.uv.y, 0.02, 1.0);
    let v = vec3<f32>(sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv);

    var scale = 0.0;
    var bias = 0.0;
    var sheen_sum = 0.0;
    let sheen_alpha = max(roughness * roughness, 0.002);

    const SAMPLES: u32 = 64u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let h = importance_sample_ggx(xi, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);

        let ndotl = max(l.z, 0.0);
        let ndoth = max(h.z, 0.0);
        let vdoth = max(dot(v, h), 0.0);

        if ndotl > 0.0 {
            let g = g_smith_ibl(ndotv, ndotl, roughness);
            let g_vis = (g * vdoth) / max(ndoth * ndotv, 1e-5);
            let fc = pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
            scale += (1.0 - fc) * g_vis;
            bias += fc * g_vis;
        }

        // Charlie sheen directional albedo integration over upper hemisphere.
        let cos_s = clamp(1.0 - xi.y, 1e-4, 1.0);
        let sin_s = sqrt(max(1.0 - cos_s * cos_s, 0.0));
        let phi_s = TAU * xi.x;
        let l_s = vec3<f32>(cos(phi_s) * sin_s, sin(phi_s) * sin_s, cos_s);
        let h_s = normalize(v + l_s);
        let ndoth_s = max(h_s.z, 0.0);
        sheen_sum += d_charlie(ndoth_s, sheen_alpha) * v_neubelt(ndotv, cos_s) * cos_s * TAU;
    }

    let inv_n = 1.0 / f32(SAMPLES);
    return vec4<f32>(
        clamp(scale * inv_n, 0.0, 1.0),
        clamp(bias * inv_n, 0.0, 1.0),
        clamp(sheen_sum * inv_n, 0.0, 1.0),
        1.0,
    );
}
"#;

pub(super) const CUBE_CONVOLVE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct BakeUniforms {
    face_roughness: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BakeUniforms;
@group(1) @binding(0) var eq_sampler: sampler;
@group(1) @binding(1) var eq_tex: texture_2d<f32>;

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

// WebGPU cubemap face direction matching `TextureViewDimension::Cube`:
// +X (0), -X (1), +Y (2), -Y (3), +Z (4), -Z (5).
fn cube_face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let s = uv.x * 2.0 - 1.0;
    let t = 1.0 - uv.y * 2.0;
    var d = vec3<f32>(0.0, 0.0, 1.0);
    switch face {
        case 0u: { d = vec3<f32>( 1.0,  t, -s); }
        case 1u: { d = vec3<f32>(-1.0,  t,  s); }
        case 2u: { d = vec3<f32>( s,  1.0, -t); }
        case 3u: { d = vec3<f32>( s, -1.0,  t); }
        case 4u: { d = vec3<f32>( s,  t,  1.0); }
        default: { d = vec3<f32>(-s,  t, -1.0); }
    }
    return normalize(d);
}

fn sample_equirect(dir: vec3<f32>) -> vec3<f32> {
    let eq_u = atan2(dir.z, dir.x) / TAU + 0.5;
    let eq_v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    let c = textureSampleLevel(eq_tex, eq_sampler, vec2<f32>(eq_u, eq_v), 0.0).rgb;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(65500.0));
}

fn tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

@fragment
fn fs_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let face = u32(u.face_roughness.x + 0.5);
    let roughness = clamp(u.face_roughness.y, 0.0, 1.0);
    let n = cube_face_dir(face, in.uv);

    if roughness <= 0.005 {
        return vec4<f32>(sample_equirect(n), 1.0);
    }

    let basis = tangent_basis(n);
    let a = roughness * roughness;
    var acc = vec3<f32>(0.0);
    var total_w = 0.0;

    const SAMPLES: u32 = 64u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0));
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let h = normalize(basis * h_local);
        let l = normalize(2.0 * dot(n, h) * h - n);
        let ndotl = max(dot(n, l), 0.0);
        if ndotl > 0.0 {
            acc += sample_equirect(l) * ndotl;
            total_w += ndotl;
        }
    }

    let out_rgb = select(sample_equirect(n), acc / total_w, total_w > 1e-5);
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(65500.0)), 1.0);
}

@fragment
fn fs_irradiance(in: FsOut) -> @location(0) vec4<f32> {
    let face = u32(u.face_roughness.x + 0.5);
    let n = cube_face_dir(face, in.uv);
    let basis = tangent_basis(n);

    // Cosine-weighted hemisphere Hammersley sampling (`pdf = cos_theta / PI` -> `E = mean(L)`).
    var acc = vec3<f32>(0.0);
    const SAMPLES: u32 = 128u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max(1.0 - xi.y, 0.0));
        let sin_theta = sqrt(max(xi.y, 0.0));
        let l_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let l = normalize(basis * l_local);
        acc += sample_equirect(l);
    }

    let irradiance = clamp(acc * (1.0 / f32(SAMPLES)), vec3<f32>(0.0), vec3<f32>(65500.0));
    return vec4<f32>(irradiance, 1.0);
}
"#;

pub(super) const SKYBOX_WGSL: &str = r#"
struct SkyboxUniforms {
    inv_view_proj: mat4x4<f32>,
    inv_view_proj_right: mat4x4<f32>,
    params: vec4<f32>,
    rotation: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SkyboxUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var prefiltered_cube: texture_cube<f32>;

struct SkyOut {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_skybox(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    var out: SkyOut;
    out.position = vec4<f32>(ndc.x, ndc.y, 1.0, 1.0);
    out.ndc = ndc;
    return out;
}

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

@fragment
fn fs_skybox(in: SkyOut) -> @location(0) vec4<f32> {
    let near_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);
    let near_p = near_h.xyz / select(near_h.w, 1e-6, abs(near_h.w) < 1e-6);
    let far_p = far_h.xyz / select(far_h.w, 1e-6, abs(far_h.w) < 1e-6);
    let world_dir = normalize(far_p - near_p);
    let env_dir = rotate_env_y(world_dir, u.rotation.x, u.rotation.y);

    let mip = clamp(u.params.x, 0.0, 1.0) * 5.0;
    let intensity = max(u.params.y, 0.0);
    let hdr = max(
        textureSampleLevel(prefiltered_cube, lin_sampler, env_dir, mip).rgb,
        vec3<f32>(0.0),
    ) * intensity;

    let ldr = tonemap_agx(max(hdr, vec3<f32>(0.0)));
    let out_rgb = select(ldr, hdr, u.params.z >= 0.5);
    return vec4<f32>(out_rgb, 1.0);
}
"#;

pub(super) const GRAB_CHAIN_WGSL: &str = r#"
struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct GrabUniforms {
    inv_src_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: GrabUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

@fragment
fn fs_grab_copy(in: FsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, lin_sampler, in.uv);
    return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_grab_downsample(in: FsOut) -> @location(0) vec4<f32> {
    let d = u.inv_src_size.xy;
    let uv = in.uv;
    // 9-tap 3x3 tent filter for smooth roughness-mip refraction blur.
    let s0 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb;
    let s1 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -d.y)).rgb * 2.0;
    let s2 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x, -d.y)).rgb;
    let s3 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  0.0)).rgb * 2.0;
    let s4 = textureSample(src_tex, lin_sampler, uv).rgb * 4.0;
    let s5 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  0.0)).rgb * 2.0;
    let s6 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb;
    let s7 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  d.y)).rgb * 2.0;
    let s8 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  d.y)).rgb;
    let blurred = max((s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8) * (1.0 / 16.0), vec3<f32>(0.0));
    return vec4<f32>(blurred, 1.0);
}
"#;
