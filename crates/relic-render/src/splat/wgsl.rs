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
    // x = data texture width in texels, y = splat count.
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SplatUniforms;
@group(0) @binding(1) var splat_data: texture_2d<f32>;

// Quad half-extent in standard deviations, and the low-pass added to the screen covariance in
// square pixels.
const EXTENT_SIGMA: f32 = 3.0;
const LOW_PASS: f32 = 0.3;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
};

fn fetch(index: u32, slot: u32) -> vec4<f32> {
    let texel = index * 4u + slot;
    let width = u.dims.x;
    return textureLoad(splat_data, vec2<u32>(texel % width, texel / width), 0);
}

@vertex
fn vs_main(@location(0) corner: vec2<f32>, @location(1) index: u32) -> VertOut {
    var out: VertOut;
    // Outside the clip volume: the triangle is discarded.
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);

    let center_opacity = fetch(index, 0u);
    let cov_a = fetch(index, 1u);
    let cov_b = fetch(index, 2u);
    let rgb = fetch(index, 3u).rgb;

    let view_pos = u.view_model * vec4<f32>(center_opacity.xyz, 1.0);
    let clip = u.proj * view_pos;
    if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
        return out;
    }

    // Jacobian of pixel position with respect to view position, taken from the projection matrix
    // so perspective and orthographic cameras share one path. Far off-axis splats are evaluated
    // at the edge of a slightly enlarged frustum to keep the linearization stable.
    let ndc = clamp(clip.xy / clip.w, vec2<f32>(-1.3), vec2<f32>(1.3));
    let half_viewport = u.viewport.xy * 0.5;
    let row_x = vec3<f32>(u.proj[0][0], u.proj[1][0], u.proj[2][0]);
    let row_y = vec3<f32>(u.proj[0][1], u.proj[1][1], u.proj[2][1]);
    let row_w = vec3<f32>(u.proj[0][3], u.proj[1][3], u.proj[2][3]);
    let jx = (row_x - ndc.x * row_w) * (half_viewport.x / clip.w);
    let jy = (row_y - ndc.y * row_w) * (half_viewport.y / clip.w);

    let basis = mat3x3<f32>(u.view_model[0].xyz, u.view_model[1].xyz, u.view_model[2].xyz);
    let cov = mat3x3<f32>(
        vec3<f32>(cov_a.x, cov_a.y, cov_a.z),
        vec3<f32>(cov_a.y, cov_a.w, cov_b.x),
        vec3<f32>(cov_a.z, cov_b.x, cov_b.y),
    );
    let view_cov = basis * cov * transpose(basis);
    let a = dot(jx, view_cov * jx) + LOW_PASS;
    let b = dot(jx, view_cov * jy);
    let c = dot(jy, view_cov * jy) + LOW_PASS;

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
    let full_axes = EXTENT_SIGMA * sqrt(vec2<f32>(lambda_major, lambda_minor));
    // A half-axis longer than the distance from the center to the farthest corner of the
    // viewport is cut there: the rest could not reach a pixel. `kept` is the fraction left.
    let reach = length((abs(clip.xy / clip.w) + vec2<f32>(1.0)) * half_viewport);
    let kept = min(vec2<f32>(1.0), vec2<f32>(reach) / full_axes);
    let half_axes = full_axes * kept;
    let major = axis * half_axes.x;
    let minor = vec2<f32>(-axis.y, axis.x) * half_axes.y;

    let offset_px = corner.x * major + corner.y * minor;
    let offset_clip = offset_px / half_viewport * clip.w;
    out.clip_pos = vec4<f32>(clip.xy + offset_clip, clip.z, clip.w);
    // In standard deviations; less than EXTENT_SIGMA at the corners of a cut quad.
    out.local = corner * EXTENT_SIGMA * kept;
    out.color = vec4<f32>(rgb, center_opacity.w);
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let alpha = in.color.a * exp(-0.5 * dot(in.local, in.local));
    if alpha < 0.00392 {
        discard;
    }
    // Premultiplied, for back-to-front "over" blending.
    return vec4<f32>(in.color.rgb * alpha, alpha);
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
    // x = data texture width in texels, y = splat count.
    dims: vec4<u32>,
};

const BUCKETS: u32 = 65536u;
const BLOCK: u32 = 256u;

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var splat_data: texture_2d<f32>;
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
    let texel = index * 4u;
    let width = s.dims.x;
    let center = textureLoad(splat_data, vec2<u32>(texel % width, texel / width), 0).xyz;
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
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= s.dims.y {
        return;
    }
    let slot = atomicAdd(&buckets[keys[index]], 1u);
    order[slot] = index;
}
"#;
