//! WGSL for the Gaussian splat pass and its optional GPU depth sort.

/// Instanced elliptical splat shader.
///
/// Each instance is one `u32` splat index. The vertex stage reads the splat's four texels from
/// the data texture, projects its 3D covariance to a 2D screen-space covariance, and stretches a
/// unit quad over the 3σ ellipse. `SplatFootprint::project` mirrors this math on the CPU.
pub(super) const SPLAT_WGSL: &str = r#"
struct SplatUniforms {
    view_model: mat4x4<f32>,
    proj: mat4x4<f32>,
    // x, y = viewport size in pixels.
    viewport: vec4<f32>,
    // x = data texture width in texels, y = splat count, z = transparency mode (0=Sorted, 1=WeightedOit, 2=Hybrid).
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SplatUniforms;
@group(0) @binding(1) var splat_data: texture_2d<u32>;

// Quad half-extent in standard deviations, and the low-pass added to the screen covariance in
// square pixels.
const EXTENT_SIGMA: f32 = 3.0;
const LOW_PASS: f32 = 0.3;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) view_depth: f32,
};

fn fetch(index: u32, slot: u32) -> vec4<u32> {
    let texel = index * 2u + slot;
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

@vertex
fn vs_main(@location(0) corner: vec2<f32>, @location(1) index: u32) -> VertOut {
    var out: VertOut;
    // Outside the clip volume: the triangle is discarded.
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

    // Jacobian of pixel position with respect to view position, taken from the projection matrix
    // so perspective and orthographic cameras share one path. Far off-axis splats are evaluated
    // at the edge of a slightly enlarged frustum to keep the linearization stable.
    // Folding `max_scale` into `jx`/`jy` undoes the `1 / max_scale^2` covariance normalization.
    let ndc_raw = clip.xy / clip.w;
    let ndc = clamp(ndc_raw, vec2<f32>(-1.3), vec2<f32>(1.3));
    let half_viewport = u.viewport.xy * 0.5;
    let row_x = vec3<f32>(u.proj[0][0], u.proj[1][0], u.proj[2][0]);
    let row_y = vec3<f32>(u.proj[0][1], u.proj[1][1], u.proj[2][1]);
    let row_w = vec3<f32>(u.proj[0][3], u.proj[1][3], u.proj[2][3]);
    let inv_w_s = scale_op.x / clip.w;
    let jx = (row_x - ndc.x * row_w) * (half_viewport.x * inv_w_s);
    let jy = (row_y - ndc.y * row_w) * (half_viewport.y * inv_w_s);

    let basis = mat3x3<f32>(u.view_model[0].xyz, u.view_model[1].xyz, u.view_model[2].xyz);
    let cov = mat3x3<f32>(
        vec3<f32>(c0.x, c0.y, c1.x),
        vec3<f32>(c0.y, c1.y, c2.x),
        vec3<f32>(c1.x, c2.x, c2.y),
    );
    let view_cov = basis * cov * transpose(basis);
    let a = dot(jx, view_cov * jx) + LOW_PASS;
    let b = dot(jx, view_cov * jy);
    let c = dot(jy, view_cov * jy) + LOW_PASS;

    // Exact sigma at which opacity * exp(-0.5 * s^2) hits the fragment discard threshold.
    let extent_sigma = min(
        EXTENT_SIGMA,
        sqrt(max(2.0 * log(opacity * (1.0 / 0.00392)), 0.0)),
    );

    // Exact oriented-ellipse AABB frustum cull: half-extents of x^T Sigma^-1 x <= extent_sigma^2
    // are extent_sigma * sqrt(a) in X and extent_sigma * sqrt(c) in Y (up to sqrt(2) tighter than
    // the rotated quad AABB, and skips eigendecomposition for off-screen splats).
    let ellipse_extent_ndc = (extent_sigma * sqrt(vec2<f32>(a, c))) / half_viewport;
    if abs(ndc_raw.x) - ellipse_extent_ndc.x > 1.0 || abs(ndc_raw.y) - ellipse_extent_ndc.y > 1.0 {
        return out;
    }

    // Eigen decomposition of the symmetric 2x2 [[a, b], [b, c]].
    let mid = 0.5 * (a + c);
    let radius = length(vec2<f32>(0.5 * (a - c), b));
    let lambda_major = mid + radius;
    let lambda_minor = max(mid - radius, 0.5 * LOW_PASS);
    var axis = vec2<f32>(b, lambda_major - a);
    if dot(axis, axis) < 1e-12 {
        axis = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a >= c);
    }
    axis = normalize(axis);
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
    let offset_clip = offset_px / half_viewport * clip.w;
    out.clip_pos = vec4<f32>(clip.xy + offset_clip, clip.z, clip.w);
    // In standard deviations; less than extent_sigma at the corners of a cut quad.
    out.local = corner * extent_sigma * kept;
    //@hook:    // The renderer's inverse matrix takes the centre back to the world.
    //@hook:    let world = color_hook_data.inv_view_proj[0] * clip;
    //@hook:    out.color = vec4<f32>(_relic_hook(rgb, world.xyz / world.w), opacity);
    out.color = vec4<f32>(rgb, opacity); //@nohook
    out.view_depth = max(-view_pos.z, 1e-4);
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.local, in.local);
    if d2 > 9.0 {
        discard;
    }
    let alpha = in.color.a * exp(-0.5 * d2);
    if alpha < 0.00392 {
        discard;
    }
    // Premultiplied, for back-to-front "over" blending.
    return vec4<f32>(in.color.rgb * alpha, alpha);
}

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
};

@fragment
fn fs_oit(in: VertOut) -> OitOut {
    let d2 = dot(in.local, in.local);
    if d2 > 9.0 {
        discard;
    }
    let alpha = in.color.a * exp(-0.5 * d2);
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
    var out: OitOut;
    out.accum = vec4<f32>(in.color.rgb * alpha * weight, alpha * weight);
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
@group(0) @binding(4) var<storage, read_write> order: array<u32>;
@group(0) @binding(5) var<storage, read_write> block_sums: array<u32>;

@compute @workgroup_size(256)
fn count_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= s.dims.y {
        return;
    }
    let texel = index * 2u;
    let width = s.dims.x;
    let t0 = textureLoad(splat_data, vec2<u32>(texel % width, texel / width), 0);
    let scale_op = unpack2x16float(t0.w);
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
        block_sums[INDIRECT_BASE + 0u] = 4u;
        block_sums[INDIRECT_BASE + 1u] = offset;
        block_sums[INDIRECT_BASE + 2u] = 0u;
        block_sums[INDIRECT_BASE + 3u] = 0u;
    }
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
}
"#;
