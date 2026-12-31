//! WGSL for the Gaussian splat pass.

/// How the fragment stage of sorted splats drops what lies outside the ellipse or below the
/// visible opacity. The picture is the same either way; the cost is not. (The order-independent
/// shader always discards: blending a zero into its two targets is no faster.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SplatCutoff {
    /// `discard`: cheapest at one sample per pixel.
    Discard,
    /// Blend a zero, which leaves the target as it is. On Apple GPUs the mere presence of a
    /// `discard` in the shader costs more than the blends it saves once a pixel has several
    /// samples: about a quarter of the frame for a million small splats at 4x MSAA.
    BlendZero,
}

impl SplatCutoff {
    /// The faster cutoff for a target with `samples` samples per pixel.
    pub(super) fn for_samples(samples: u32) -> Self {
        if samples > 1 {
            Self::BlendZero
        } else {
            Self::Discard
        }
    }

    fn early_wgsl(self) -> &'static str {
        match self {
            Self::Discard => "if e2 > MAX_E2 { discard; }",
            Self::BlendZero => "if e2 > MAX_E2 { return vec4<f32>(0.0); }",
        }
    }

    fn alpha_wgsl(self) -> &'static str {
        match self {
            Self::Discard => "if out_col.a < MIN_ALPHA { discard; }",
            Self::BlendZero => "if out_col.a < MIN_ALPHA { return vec4<f32>(0.0); }",
        }
    }
}

/// Builds the instanced elliptical splat WGSL shader, optionally enabling `enable f16;`
/// half-precision fragment varyings and math when the device can pass `f16` values between the
/// shader stages.
pub(super) fn splat_wgsl(shader_f16: bool, cutoff: SplatCutoff) -> String {
    let source = SPLAT_WGSL_TEMPLATE
        .replace("__CUTOFF_EARLY__", cutoff.early_wgsl())
        .replace("__CUTOFF_ALPHA__", cutoff.alpha_wgsl());
    if shader_f16 {
        format!(
            "enable f16;\n{}",
            source
                .replace("__V4__", "vec4<f16>")
                .replace("__V2__", "vec2<f16>")
                .replace("__F__", "f16")
        )
    } else {
        source
            .replace("__V4__", "vec4<f32>")
            .replace("__V2__", "vec2<f32>")
            .replace("__F__", "f32")
    }
}

/// Instanced elliptical splat shader template.
///
/// Each instance is either one `u32` splat index (`vs_main`) or one pre-projected 32-byte
/// `ProjectedSplat` record (`vs_projected`). `SplatFootprint::project` mirrors this math on CPU.
const SPLAT_WGSL_TEMPLATE: &str = r#"
struct SplatUniforms {
    view_model: mat4x4<f32>,
    proj: mat4x4<f32>,
    // x, y = viewport size in pixels, z = min_opacity.
    viewport: vec4<f32>,
    // x = data texture width in texels, y = splat count, z = transparency mode
    // (0=Sorted, 1=WeightedOit, 2=Hybrid), w = log2(width) when width is a power of two (0 otherwise).
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SplatUniforms;
@group(0) @binding(1) var splat_data: texture_2d<u32>;

const LOW_PASS: f32 = 0.3;
// 2.62^2 * 0.5 * log2(e): tight 2.62-sigma cutoff (-24% quad area vs 3-sigma while preserving >94.1% 1-sigma moment).
const MAX_E2_F32: f32 = 4.9516183;
// sqrt(2.0 * ln(2)) = 1.0 / sqrt(0.5 * log2(e)).
const INV_SQRT_HALF_LOG2E: f32 = 1.177410022515;
const MAX_E2: __F__ = __F__(4.9516183);
const MIN_ALPHA: __F__ = __F__(0.00392);

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    // The billboard has w = 1 everywhere, so there is no perspective to correct for.
    @location(0) @interpolate(linear) local: __V2__,
    // Pre-multiplied `(rgb * opacity, opacity)` unpacked once per vertex.
    @location(1) @interpolate(flat) premul_color: __V4__,
};

struct OitVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: __V2__,
    @location(1) @interpolate(flat) color_packed: vec2<u32>,
    @location(2) @interpolate(flat) view_depth: f32,
};

struct ProjectedCorner {
    clip_pos: vec4<f32>,
    local: vec2<f32>,
    color: vec4<f32>,
    view_depth: f32,
};

fn fetch(index: u32, slot: u32) -> vec4<u32> {
    let texel = index * 2u + slot;
    let shift = u.dims.w;
    if shift != 0u {
        let mask = u.dims.x - 1u;
        return textureLoad(splat_data, vec2<u32>(texel & mask, texel >> shift), 0);
    }
    let width = u.dims.x;
    return textureLoad(splat_data, vec2<u32>(texel % width, texel / width), 0);
}

fn unpack_rgb9e5(bits: u32) -> vec3<f32> {
    let e = f32((bits >> 27u) & 31u);
    let scale = exp2(e - 24.0);
    return vec3<f32>(
        f32(bits & 511u),
        f32((bits >> 9u) & 511u),
        f32((bits >> 18u) & 511u),
    ) * scale;
}

fn project_corner(corner: vec2<f32>, index: u32) -> ProjectedCorner {
    var out: ProjectedCorner;
    // Outside the clip volume: degenerate zero-area point discarded before fragment shading.
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.view_depth = 1.0;

    let t0 = fetch(index, 0u);
    let scale_op = unpack2x16float(t0.w);
    let opacity = scale_op.y;
    let min_opacity = max(u.viewport.z, 0.00392);
    if opacity < min_opacity {
        return out;
    }

    let center = bitcast<vec3<f32>>(t0.xyz);
    let view_pos = u.view_model * vec4<f32>(center, 1.0);
    let clip = u.proj * view_pos;
    if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
        return out;
    }

    let t1 = fetch(index, 1u);
    let c0 = unpack2x16float(t1.x);
    let c1 = unpack2x16float(t1.y);
    let c2 = unpack2x16float(t1.z);

    let inv_w = 1.0 / clip.w;
    let ndc_raw = clip.xy * inv_w;
    let ndc = clamp(ndc_raw, vec2<f32>(-1.3), vec2<f32>(1.3));
    let half_viewport = u.viewport.xy * 0.5;
    let row_x = vec3<f32>(u.proj[0][0], u.proj[1][0], u.proj[2][0]);
    let row_y = vec3<f32>(u.proj[0][1], u.proj[1][1], u.proj[2][1]);
    let row_w = vec3<f32>(u.proj[0][3], u.proj[1][3], u.proj[2][3]);
    let inv_w_s = scale_op.x * inv_w;
    let jx = (row_x - ndc.x * row_w) * (half_viewport.x * inv_w_s);
    let jy = (row_y - ndc.y * row_w) * (half_viewport.y * inv_w_s);

    let b0 = u.view_model[0].xyz;
    let b1 = u.view_model[1].xyz;
    let b2 = u.view_model[2].xyz;
    let tx = vec3<f32>(dot(b0, jx), dot(b1, jx), dot(b2, jx));
    let ty = vec3<f32>(dot(b0, jy), dot(b1, jy), dot(b2, jy));
    let c_tx = vec3<f32>(
        c0.x * tx.x + c0.y * tx.y + c1.x * tx.z,
        c0.y * tx.x + c1.y * tx.y + c2.x * tx.z,
        c1.x * tx.x + c2.x * tx.y + c2.y * tx.z,
    );
    let c_ty = vec3<f32>(
        c0.x * ty.x + c0.y * ty.y + c1.x * ty.z,
        c0.y * ty.x + c1.y * ty.y + c2.x * ty.z,
        c1.x * ty.x + c2.x * ty.y + c2.y * ty.z,
    );
    let a = dot(tx, c_tx) + LOW_PASS;
    let b = dot(ty, c_tx);
    let c = dot(ty, c_ty) + LOW_PASS;

    // Exact sigma at which opacity * exp(-0.5 * s^2) hits the opacity cutoff threshold.
    let max_e2 = min(MAX_E2_F32, max(log2(opacity / min_opacity), 0.0));
    let local_r = sqrt(max_e2);
    let extent_sigma = local_r * INV_SQRT_HALF_LOG2E;

    // Exact oriented-ellipse AABB frustum cull before eigendecomposition.
    let inv_half_vp = 1.0 / half_viewport;
    let ellipse_extent_ndc = (extent_sigma * sqrt(vec2<f32>(a, c))) * inv_half_vp;
    if abs(ndc_raw.x) - ellipse_extent_ndc.x > 1.0 || abs(ndc_raw.y) - ellipse_extent_ndc.y > 1.0 {
        return out;
    }

    let mid = 0.5 * (a + c);
    let radius = length(vec2<f32>(0.5 * (a - c), b));
    let lambda_major = mid + radius;
    let lambda_minor = max(mid - radius, 0.5 * LOW_PASS);
    var axis = vec2<f32>(b, lambda_major - a);
    let axis_len2 = dot(axis, axis);
    if axis_len2 < 1e-12 {
        axis = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a >= c);
    } else {
        axis = axis * inverseSqrt(axis_len2);
    }
    let full_axes = extent_sigma * sqrt(vec2<f32>(lambda_major, lambda_minor));
    let reach = 1.1547005 * length((abs(ndc_raw) + vec2<f32>(1.0)) * half_viewport);
    let kept = min(vec2<f32>(1.0), vec2<f32>(reach) / max(full_axes, vec2<f32>(1e-5)));
    let half_axes = full_axes * kept;
    let major = axis * half_axes.x;
    let minor = vec2<f32>(-axis.y, axis.x) * half_axes.y;

    let rgb = unpack_rgb9e5(t1.w);
    let offset_px = corner.x * major + corner.y * minor;
    let offset_ndc = offset_px * inv_half_vp;
    out.clip_pos = vec4<f32>(ndc_raw + offset_ndc, clip.z * inv_w, 1.0);
    out.local = corner * (local_r * kept);
    //@hook:    // The renderer's inverse matrix takes the centre back to the world.
    //@hook:    let world = color_hook_data.inv_view_proj[0] * clip;
    //@hook:    out.color = vec4<f32>(_relic_hook(rgb, world.xyz / world.w), opacity);
    out.color = vec4<f32>(rgb, opacity); //@nohook
    out.view_depth = max(-view_pos.z, 1e-4);
    return out;
}

@vertex
fn vs_main(@location(0) corner: vec2<f32>, @location(1) index: u32) -> VertOut {
    let p = project_corner(corner, index);
    var out: VertOut;
    out.clip_pos = p.clip_pos;
    out.local = __V2__(p.local);
    let opacity = clamp(p.color.w, 0.0, 1.0);
    let premul_rgb = min(p.color.xyz * opacity, vec3<f32>(65504.0));
    out.premul_color = __V4__(vec4<f32>(premul_rgb, opacity));
    return out;
}

@vertex
fn vs_oit(@location(0) corner: vec2<f32>, @location(1) index: u32) -> OitVertOut {
    let p = project_corner(corner, index);
    var out: OitVertOut;
    out.clip_pos = p.clip_pos;
    out.local = __V2__(p.local);
    out.color_packed = vec2<u32>(
        pack2x16float(p.color.xy),
        pack2x16float(p.color.zw),
    );
    out.view_depth = p.view_depth;
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let e2 = dot(in.local, in.local);
    __CUTOFF_EARLY__
    let out_col = in.premul_color * exp2(-e2);
    __CUTOFF_ALPHA__
    return vec4<f32>(out_col);
}

@fragment
fn fs_taa_mask(in: VertOut) -> @location(0) vec4<f32> {
    let e2 = dot(in.local, in.local);
    if e2 > MAX_E2 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let raw = in.premul_color.a * exp2(-e2);
    let w = select(clamp(f32(raw) * 1.15, 0.0, 0.95), 0.0, raw < MIN_ALPHA);
    return vec4<f32>(w, 0.0, 0.0, 1.0);
}

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
};

@fragment
fn fs_oit(in: OitVertOut) -> OitOut {
    let e2 = dot(in.local, in.local);
    if e2 > MAX_E2 {
        discard;
    }
    let c0 = unpack2x16float(in.color_packed.x);
    let c1 = unpack2x16float(in.color_packed.y);
    let alpha = f32(__F__(c1.y) * exp2(-e2));
    if alpha < 0.00392 {
        discard;
    }
    let z = max(in.view_depth, 1e-4);
    var weight: f32;
    if u.dims.z == 2u {
        let inv_z = 1.0 / max(z, 0.05);
        let inv_z2 = inv_z * inv_z;
        let depth_term = inv_z2 * inv_z2 * inv_z;
        weight = clamp(alpha * (0.2 + 5000.0 * alpha * alpha * depth_term), 1e-1, 3e3);
    } else {
        let z_5 = z * 0.2;
        let z_200 = z * 0.005;
        let z_200_2 = z_200 * z_200;
        let z_200_6 = z_200_2 * z_200_2 * z_200_2;
        weight = clamp(alpha * (10.0 / (1e-5 + z_5 * z_5 + z_200_6)), 1e-1, 3e3);
    }
    let rgb = vec3<f32>(c0.x, c0.y, c1.x);
    var out: OitOut;
    out.accum = vec4<f32>(rgb * (alpha * weight), alpha * weight);
    out.reveal = alpha;
    return out;
}
"#;

/// Fullscreen resolve shader that composites the OIT accumulation and revealage buffers onto the
/// destination color target using premultiplied alpha blending.
pub(super) const SPLAT_OIT_RESOLVE_WGSL: &str = r#"
@group(0) @binding(0) var accum_tex: texture_2d<f32>;
@group(0) @binding(1) var reveal_tex: texture_2d<f32>;

@vertex
fn vs_resolve(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(accum_tex);
    let px = min(vec2<u32>(pos.xy), dims - vec2<u32>(1u));
    let accum = textureLoad(accum_tex, px, 0);
    let reveal = clamp(textureLoad(reveal_tex, px, 0).r, 0.0, 1.0);
    let coverage = 1.0 - reveal;
    if coverage < 1e-4 || accum.a < 1e-6 {
        discard;
    }
    let avg_color = accum.rgb / max(accum.a, 1e-6);
    return vec4<f32>(avg_color * coverage, coverage);
}
"#;
