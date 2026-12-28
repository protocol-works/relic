//! WGSL for the Gaussian splat pass and its optional GPU depth sort.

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

    /// WGSL that turns the raw `falloff` of a fragment into its `alpha`.
    fn wgsl(self) -> &'static str {
        match self {
            Self::Discard => {
                "if e2 > MAX_E2 || falloff < MIN_ALPHA { discard; }
    let alpha = f32(falloff);"
            }
            Self::BlendZero => {
                "let alpha = f32(select(falloff, __F__(0.0), e2 > MAX_E2 || falloff < MIN_ALPHA));"
            }
        }
    }
}

/// Builds the instanced elliptical splat WGSL shader, optionally enabling `enable f16;`
/// half-precision fragment varyings and math when the device supports `SHADER_F16`.
pub(super) fn splat_wgsl(shader_f16: bool, cutoff: SplatCutoff) -> String {
    let source = SPLAT_WGSL_TEMPLATE.replace("__CUTOFF__", cutoff.wgsl());
    if shader_f16 {
        format!(
            "enable f16;\n{}",
            source
                .replace("__V2__", "vec2<f16>")
                .replace("__F__", "f16")
        )
    } else {
        source
            .replace("__V2__", "vec2<f32>")
            .replace("__F__", "f32")
    }
}

/// Instanced elliptical splat shader template.
///
/// Each instance is one `u32` splat index. The vertex stage reads the splat's two texels from
/// the data texture, projects its 3D covariance to a 2D screen-space covariance, and stretches a
/// tight opacity-aware quad over the projected ellipse. `SplatFootprint::project` mirrors this
/// math on the CPU.
const SPLAT_WGSL_TEMPLATE: &str = r#"
// Pure-WGSL IEEE-754 half-float pack/unpack shim; remove once `rune-wgsl/src/msl/` lowers
// `{pack,unpack}2x16float` directly to Metal's `as_type<uint>(half2(...))` / `float2(as_type<half2>(...))`.
fn _relic_f32_to_f16_bits(val: f32) -> u32 {
    let b = bitcast<u32>(val);
    let sign = (b >> 16u) & 0x8000u;
    let exp = i32((b >> 23u) & 0xffu) - 112;
    let mant = b & 0x007fffffu;
    if exp <= 0 {
        if exp < -10 { return sign; }
        return sign | ((mant | 0x00800000u) >> u32(14 - exp));
    }
    if exp >= 31 {
        return sign | 0x7c00u | select(0u, 0x0200u, (b & 0x7fffffffu) > 0x7f800000u);
    }
    return sign | (u32(exp) << 10u) | (mant >> 13u);
}

fn _relic_f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if exp == 0u {
        if mant == 0u { return bitcast<f32>(sign); }
        let v = f32(mant) * (1.0 / 16777216.0);
        return select(v, -v, sign != 0u);
    }
    if exp == 31u {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn _relic_pack2x16float(v: vec2<f32>) -> u32 {
    return _relic_f32_to_f16_bits(v.x) | (_relic_f32_to_f16_bits(v.y) << 16u);
}

fn _relic_unpack2x16float(p: u32) -> vec2<f32> {
    return vec2<f32>(_relic_f16_bits_to_f32(p & 0xffffu), _relic_f16_bits_to_f32(p >> 16u));
}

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

// Quad half-extent in standard deviations, and the low-pass added to the screen covariance in
// square pixels.
const EXTENT_SIGMA: f32 = 3.0;
const LOW_PASS: f32 = 0.3;
// sqrt(0.5 * log2(e)) = sqrt(0.721347520444) so exp(-0.5 * d2) == exp2(-dot(local, local)).
const SQRT_HALF_LOG2E: f32 = 0.849321800288;
// 9.0 * 0.5 * log2(e): cutoff corresponding to d2 > 9.0 (3 sigma).
const MAX_E2_F32: f32 = 6.4921277;
// sqrt(2.0 * ln(2)) = 1.0 / sqrt(0.5 * log2(e)).
const INV_SQRT_HALF_LOG2E: f32 = 1.177410022515;
const MAX_E2: __F__ = __F__(6.4921277);
const MIN_ALPHA: __F__ = __F__(0.00392);

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    // The billboard has w = 1 everywhere, so there is no perspective to correct for.
    @location(0) @interpolate(linear) local: __V2__,
    @location(1) @interpolate(flat) color_packed: vec2<u32>,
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
    // Outside the clip volume: the triangle is discarded.
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.view_depth = 1.0;

    let t0 = fetch(index, 0u);
    let scale_op = _relic_unpack2x16float(t0.w);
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
    let c0 = _relic_unpack2x16float(t1.x);
    let c1 = _relic_unpack2x16float(t1.y);
    let c2 = _relic_unpack2x16float(t1.z);

    // Jacobian of pixel position with respect to view position, taken from the projection matrix
    // so perspective and orthographic cameras share one path. Far off-axis splats are evaluated
    // at the edge of a slightly enlarged frustum to keep the linearization stable.
    // Folding `max_scale` into `jx`/`jy` undoes the `1 / max_scale^2` covariance normalization.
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

    // Transform jx and jy into model space via transpose(basis) instead of building the full
    // 3x3 view_cov = basis * cov * transpose(basis), cutting covariance projection ALU in half.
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

    // Exact sigma at which opacity * exp(-0.5 * s^2) hits the fragment discard threshold.
    let max_e2 = min(MAX_E2_F32, max(log2(opacity * (1.0 / 0.00392)), 0.0));
    let local_r = sqrt(max_e2);
    let extent_sigma = local_r * INV_SQRT_HALF_LOG2E;

    // Exact oriented-ellipse AABB frustum cull: half-extents of x^T Sigma^-1 x <= extent_sigma^2
    // are extent_sigma * sqrt(a) in X and extent_sigma * sqrt(c) in Y (up to sqrt(2) tighter than
    // the rotated quad AABB, and skips eigendecomposition for off-screen splats).
    let inv_half_vp = 1.0 / half_viewport;
    let ellipse_extent_ndc = (extent_sigma * sqrt(vec2<f32>(a, c))) * inv_half_vp;
    if abs(ndc_raw.x) - ellipse_extent_ndc.x > 1.0 || abs(ndc_raw.y) - ellipse_extent_ndc.y > 1.0 {
        return out;
    }

    // Eigen decomposition of the symmetric 2x2 [[a, b], [b, c]].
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
    // A half-axis longer than the distance from the center to the farthest corner of the
    // viewport is cut there: the rest could not reach a pixel. `kept` is the fraction left.
    let reach = length((abs(ndc_raw) + vec2<f32>(1.0)) * half_viewport);
    let kept = min(vec2<f32>(1.0), vec2<f32>(reach) / max(full_axes, vec2<f32>(1e-5)));
    let half_axes = full_axes * kept;
    let major = axis * half_axes.x;
    let minor = vec2<f32>(-axis.y, axis.x) * half_axes.y;

    let rgb = unpack_rgb9e5(t1.w);
    let offset_px = corner.x * major + corner.y * minor;
    let offset_ndc = offset_px * inv_half_vp;
    // Emit pre-divided NDC with w = 1.0 (identical after perspective divide since clip.z/clip.w
    // are constant across the billboard) to avoid redundant clip.w multiplies.
    out.clip_pos = vec4<f32>(ndc_raw + offset_ndc, clip.z * inv_w, 1.0);
    // Scaled by sqrt(0.5 * log2(e)) so fs evaluates exp2(-dot(local, local)) directly.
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
    // Finite: a colour hook may exceed a half float, and infinity times zero is not a number.
    let color = min(p.color, vec4<f32>(65504.0));
    out.color_packed = vec2<u32>(_relic_pack2x16float(color.xy), _relic_pack2x16float(color.zw));
    return out;
}

@vertex
fn vs_projected(
    @location(0) corner: vec2<f32>,
    @location(1) center_depth_lx: vec4<f32>,
    @location(2) axes: vec4<f32>,
    @location(3) color_ly: vec4<u32>,
) -> VertOut {
    var out: VertOut;
    out.clip_pos = vec4<f32>(
        center_depth_lx.xy + corner.x * axes.xy + corner.y * axes.zw,
        center_depth_lx.z,
        1.0,
    );
    let local_scale = vec2<f32>(center_depth_lx.w, bitcast<f32>(color_ly.z));
    out.local = __V2__(corner * local_scale);
    out.color_packed = color_ly.xy;
    return out;
}

@vertex
fn vs_oit(@location(0) corner: vec2<f32>, @location(1) index: u32) -> OitVertOut {
    let p = project_corner(corner, index);
    var out: OitVertOut;
    out.clip_pos = p.clip_pos;
    out.local = __V2__(p.local);
    out.color_packed = vec2<u32>(
        _relic_pack2x16float(p.color.xy),
        _relic_pack2x16float(p.color.zw),
    );
    out.view_depth = p.view_depth;
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let e2 = dot(in.local, in.local);
    let c0 = _relic_unpack2x16float(in.color_packed.x);
    let c1 = _relic_unpack2x16float(in.color_packed.y);
    let falloff = __F__(c1.y) * exp2(-e2);
    __CUTOFF__
    // Premultiplied, for back-to-front "over" blending.
    return vec4<f32>(vec3<f32>(c0.x, c0.y, c1.x) * alpha, alpha);
}

@fragment
fn fs_taa_mask(in: VertOut) -> @location(0) vec4<f32> {
    let e2 = dot(in.local, in.local);
    let c1 = _relic_unpack2x16float(in.color_packed.y);
    let raw = __F__(c1.y) * exp2(-e2);
    let w = select(clamp(f32(raw) * 1.15, 0.0, 0.95), 0.0, e2 > MAX_E2 || raw < MIN_ALPHA);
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
    let c0 = _relic_unpack2x16float(in.color_packed.x);
    let c1 = _relic_unpack2x16float(in.color_packed.y);
    let alpha = f32(__F__(c1.y) * exp2(-e2));
    if alpha < 0.00392 {
        discard;
    }
    let z = max(in.view_depth, 1e-4);
    var weight: f32;
    if u.dims.z == 2u {
        // Hybrid OIT (Hahlbohm et al., Eurographics 2025 inspired):
        // steeper depth + opacity weighting so near/opaque splats dominate background splats
        // while staying C-infinity continuous, order-independent, and above fp16 normal floor.
        let inv_z = 1.0 / max(z, 0.05);
        let inv_z2 = inv_z * inv_z;
        let depth_term = inv_z2 * inv_z2 * inv_z;
        weight = clamp(alpha * (0.2 + 5000.0 * alpha * alpha * depth_term), 1e-1, 3e3);
    } else {
        // Weighted Blended OIT (McGuire & Bavoil 2013).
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

/// Single-digit 16-bit radix (counting) sort of splat indices by view depth, farthest first.
///
/// Four dispatches: `count_keys` quantizes each splat's depth and builds the histogram,
/// `sum_blocks` and `prefix_sum` turn the histogram into bucket offsets (256 blocks of 256
/// buckets, each block handled by one invocation), and `scatter` writes each index to its slot.
/// The output buffer is the render pass's instance buffer, so nothing is read back.
#[cfg(feature = "compute")]
pub(super) const SPLAT_SORT_WGSL: &str = r#"
// Pure-WGSL IEEE-754 half-float unpack shim; remove once `rune-wgsl/src/msl/` lowers `unpack2x16float`.
fn _relic_f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if exp == 0u {
        if mant == 0u { return bitcast<f32>(sign); }
        let v = f32(mant) * (1.0 / 16777216.0);
        return select(v, -v, sign != 0u);
    }
    if exp == 31u {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn _relic_unpack2x16float(p: u32) -> vec2<f32> {
    return vec2<f32>(_relic_f16_bits_to_f32(p & 0xffffu), _relic_f16_bits_to_f32(p >> 16u));
}

struct SortUniforms {
    // Row 2 of view * model: dot with (center, 1) gives view-space z.
    depth_row: vec4<f32>,
    // x = nearest distance keyed, y = key coordinate of the farthest distance, z = keys per
    // unit of key coordinate, w = 1 when the coordinate is logarithmic.
    range: vec4<f32>,
    // x = data texture width in texels, y = splat count, z = frustum_cull (0/1), w = 0.
    dims: vec4<u32>,
    // x = min_opacity threshold, yzw = unused.
    cull_params: vec4<f32>,
    // Model -> clip matrix (proj * view_model) for near/far & fast center-in-frustum test.
    clip_from_model: mat4x4<f32>,
    // Four normalized model-space side frustum planes (left, right, bottom, top), padded by
    // the sub-pixel low-pass filter width.
    side_planes: array<vec4<f32>, 4>,
};

const BUCKETS: u32 = 65536u;
const BLOCK: u32 = 256u;
const CULLED_KEY: u32 = 0xffffffffu;
// Tail of `block_sums` holds the 4-u32 DrawIndirectArgs: [vertex_count, instance_count, 0, 0].
const INDIRECT_BASE: u32 = 256u;

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var splat_data: texture_2d<u32>;
@group(0) @binding(2) var<storage, read_write> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> buckets: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> block_sums: array<u32>;

@compute @workgroup_size(256)
fn count_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= s.dims.y {
        return;
    }
    let texel = index * 2u;
    let width = s.dims.x;
    let shift = s.dims.w;
    let coord = select(
        vec2<u32>(texel % width, texel / width),
        vec2<u32>(texel & (width - 1u), texel >> shift),
        shift != 0u,
    );
    let t0 = textureLoad(splat_data, coord, 0);
    let scale_op = _relic_unpack2x16float(t0.w);
    if scale_op.y < s.cull_params.x {
        keys[index] = CULLED_KEY;
        return;
    }
    let center = bitcast<vec3<f32>>(t0.xyz);
    if s.dims.z != 0u {
        let clip = s.clip_from_model * vec4<f32>(center, 1.0);
        if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            keys[index] = CULLED_KEY;
            return;
        }
        // Fast path: center inside NDC box cannot be outside any side plane.
        if abs(clip.x) > clip.w || abs(clip.y) > clip.w {
            let radius = 3.0 * scale_op.x;
            for (var p = 0u; p < 4u; p += 1u) {
                let plane = s.side_planes[p];
                if dot(plane.xyz, center) + plane.w < -radius {
                    keys[index] = CULLED_KEY;
                    return;
                }
            }
        }
    }
    // Distance in front of the camera, mapped so that the farthest keyed distance is key 0.
    let distance = max(-dot(s.depth_row, vec4<f32>(center, 1.0)), s.range.x);
    var coordinate = distance - s.range.x;
    if s.range.w > 0.5 {
        coordinate = log(distance / s.range.x);
    }
    let key = u32(clamp((s.range.y - coordinate) * s.range.z, 0.0, f32(BUCKETS - 1u)));
    keys[index] = key;
    atomicAdd(&buckets[key], 1u);
}

// One invocation per block of 256 buckets: its total count.
@compute @workgroup_size(256)
fn sum_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = id.x * BLOCK;
    var total = 0u;
    for (var k = 0u; k < BLOCK; k += 1u) {
        total += atomicLoad(&buckets[first + k]);
    }
    block_sums[id.x] = total;
}

// One invocation per block: replace each count with the number of splats in earlier buckets.
@compute @workgroup_size(256)
fn prefix_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    var offset = 0u;
    for (var block = 0u; block < id.x; block += 1u) {
        offset += block_sums[block];
    }
    let first = id.x * BLOCK;
    for (var k = 0u; k < BLOCK; k += 1u) {
        let count = atomicLoad(&buckets[first + k]);
        atomicStore(&buckets[first + k], offset);
        offset += count;
    }
    if id.x == 255u {
        block_sums[INDIRECT_BASE + 0u] = 6u;
        block_sums[INDIRECT_BASE + 1u] = offset;
        block_sums[INDIRECT_BASE + 2u] = 0u;
        block_sums[INDIRECT_BASE + 3u] = 0u;
    }
}
"#;

/// Fused sequential scatter + screen-space ellipse projection (`--features compute`).
///
/// Reads splat texels sequentially by `id.x` (100% coalesced) and writes both the sorted index
/// (`order[slot]`) and the 32-byte `ProjectedSplat` record (`projected[slot]`).
#[cfg(feature = "compute")]
pub(super) const SPLAT_SCATTER_WGSL: &str = r#"
// Pure-WGSL IEEE-754 half-float pack/unpack shim; remove once `rune-wgsl/src/msl/` lowers `{pack,unpack}2x16float`.
fn _relic_f32_to_f16_bits(val: f32) -> u32 {
    let b = bitcast<u32>(val);
    let sign = (b >> 16u) & 0x8000u;
    let exp = i32((b >> 23u) & 0xffu) - 112;
    let mant = b & 0x007fffffu;
    if exp <= 0 {
        if exp < -10 { return sign; }
        return sign | ((mant | 0x00800000u) >> u32(14 - exp));
    }
    if exp >= 31 {
        return sign | 0x7c00u | select(0u, 0x0200u, (b & 0x7fffffffu) > 0x7f800000u);
    }
    return sign | (u32(exp) << 10u) | (mant >> 13u);
}

fn _relic_f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if exp == 0u {
        if mant == 0u { return bitcast<f32>(sign); }
        let v = f32(mant) * (1.0 / 16777216.0);
        return select(v, -v, sign != 0u);
    }
    if exp == 31u {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn _relic_pack2x16float(v: vec2<f32>) -> u32 {
    return _relic_f32_to_f16_bits(v.x) | (_relic_f32_to_f16_bits(v.y) << 16u);
}

fn _relic_unpack2x16float(p: u32) -> vec2<f32> {
    return vec2<f32>(_relic_f16_bits_to_f32(p & 0xffffu), _relic_f16_bits_to_f32(p >> 16u));
}

struct SortUniforms {
    depth_row: vec4<f32>,
    range: vec4<f32>,
    dims: vec4<u32>,
    cull_params: vec4<f32>,
    clip_from_model: mat4x4<f32>,
    side_planes: array<vec4<f32>, 4>,
};

struct SplatUniforms {
    view_model: mat4x4<f32>,
    proj: mat4x4<f32>,
    viewport: vec4<f32>,
    dims: vec4<u32>,
};

struct ProjectedSplat {
    // xy = ndc_raw, z = clip.z / clip.w, w = local_scale.x
    center_depth_lx: vec4<f32>,
    // xy = major_ndc, zw = minor_ndc
    axes: vec4<f32>,
    // xy = color_packed (f16x4 rgba), z = bitcast<u32>(local_scale.y), w = unused
    color_ly: vec4<u32>,
};

const CULLED_KEY: u32 = 0xffffffffu;
const LOW_PASS: f32 = 0.3;
const MAX_E2_F32: f32 = 6.4921277;
const INV_SQRT_HALF_LOG2E: f32 = 1.177410022515;

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var splat_data: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> buckets: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> order: array<u32>;
@group(0) @binding(5) var<uniform> u: SplatUniforms;
@group(0) @binding(6) var<storage, read_write> projected: array<ProjectedSplat>;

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

fn culled_splat() -> ProjectedSplat {
    var out: ProjectedSplat;
    out.center_depth_lx = vec4<f32>(0.0, 0.0, 2.0, 0.0);
    out.axes = vec4<f32>(0.0);
    out.color_ly = vec4<u32>(0u);
    return out;
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= s.dims.y {
        return;
    }
    let key = keys[index];
    if key == CULLED_KEY {
        return;
    }
    let slot = atomicAdd(&buckets[key], 1u);
    order[slot] = index;

    let t0 = fetch(index, 0u);
    let scale_op = _relic_unpack2x16float(t0.w);
    let opacity = scale_op.y;
    let min_opacity = max(u.viewport.z, 0.00392);
    if opacity < min_opacity {
        projected[slot] = culled_splat();
        return;
    }

    let center = bitcast<vec3<f32>>(t0.xyz);
    let view_pos = u.view_model * vec4<f32>(center, 1.0);
    let clip = u.proj * view_pos;
    if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
        projected[slot] = culled_splat();
        return;
    }

    let t1 = fetch(index, 1u);
    let c0 = _relic_unpack2x16float(t1.x);
    let c1 = _relic_unpack2x16float(t1.y);
    let c2 = _relic_unpack2x16float(t1.z);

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

    let max_e2 = min(MAX_E2_F32, max(log2(opacity * (1.0 / 0.00392)), 0.0));
    let local_r = sqrt(max_e2);
    let extent_sigma = local_r * INV_SQRT_HALF_LOG2E;

    let inv_half_vp = 1.0 / half_viewport;
    let ellipse_extent_ndc = (extent_sigma * sqrt(vec2<f32>(a, c))) * inv_half_vp;
    if abs(ndc_raw.x) - ellipse_extent_ndc.x > 1.0 || abs(ndc_raw.y) - ellipse_extent_ndc.y > 1.0 {
        projected[slot] = culled_splat();
        return;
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
    let reach = length((abs(ndc_raw) + vec2<f32>(1.0)) * half_viewport);
    let kept = min(vec2<f32>(1.0), vec2<f32>(reach) / max(full_axes, vec2<f32>(1e-5)));
    let half_axes = full_axes * kept;
    let major_ndc = (axis * half_axes.x) * inv_half_vp;
    let minor_ndc = (vec2<f32>(-axis.y, axis.x) * half_axes.y) * inv_half_vp;

    let rgb = min(unpack_rgb9e5(t1.w), vec3<f32>(65504.0));
    let local_scale = kept * local_r;

    var out: ProjectedSplat;
    out.center_depth_lx = vec4<f32>(ndc_raw.x, ndc_raw.y, clip.z * inv_w, local_scale.x);
    out.axes = vec4<f32>(major_ndc.x, major_ndc.y, minor_ndc.x, minor_ndc.y);
    out.color_ly = vec4<u32>(
        _relic_pack2x16float(rgb.xy),
        _relic_pack2x16float(vec2<f32>(rgb.z, opacity)),
        bitcast<u32>(local_scale.y),
        0u,
    );
    projected[slot] = out;
}
"#;
