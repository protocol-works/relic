//! GPU uniform layout ([`VsmUniforms`], [`GpuVsmClipmap`]) and WGSL PCF virtual-shadow sampling +
//! debug-page visualization shader code for [`super::VirtualShadowPass`].

use bytemuck::{Pod, Zeroable};
use relic_core::{MAX_VSM_CLIPMAP_LEVELS, MAX_VSM_PAGES_PER_CLIPMAP};

/// `@group(0)` uniform-buffer binding slot for [`VsmUniforms`] in [`crate::Renderer`]'s lit-scene
/// bind group.
pub const VSM_UNIFORM_BINDING: u32 = 12;

/// Sentinel shadow-slot index (`16.0`) stored in `GpuLight::spot_shadow[2]` on a directional light
/// shaded through [`super::VirtualShadowPass`] instead of the `0..16` [`crate::ShadowAtlas`] slots.
pub const VSM_SHADOW_SLOT_SENTINEL: f32 = 16.0;

/// Maximum virtual page table capacity across all clipmaps (`6 * 16 * 16 = 1536` virtual pages).
pub const MAX_VSM_TOTAL_VIRTUAL_PAGES: usize =
    (MAX_VSM_CLIPMAP_LEVELS * MAX_VSM_PAGES_PER_CLIPMAP * MAX_VSM_PAGES_PER_CLIPMAP) as usize;

/// Number of `vec4<u32>` elements packing [`MAX_VSM_TOTAL_VIRTUAL_PAGES`] (`384`).
pub const VSM_PAGE_TABLE_VEC4S: usize = MAX_VSM_TOTAL_VIRTUAL_PAGES / 4;

/// Page-table bit `0`: set when the virtual page is mapped to a valid physical `128 × 128` tile.
pub const VSM_PAGE_RESIDENT_BIT: u32 = 1 << 0;

/// Page-table bit `17`: set when the physical tile was rasterized during the current frame (`0`
/// when served from the cross-frame static page cache).
pub const VSM_PAGE_RENDERED_THIS_FRAME_BIT: u32 = 1 << 17;

/// Packs physical tile coordinates `(phys_col, phys_row)` and `rendered_this_frame` into a
/// resident 32-bit virtual page-table entry.
#[inline]
#[must_use]
pub const fn pack_vsm_page_entry(phys_col: u32, phys_row: u32, rendered_this_frame: bool) -> u32 {
    VSM_PAGE_RESIDENT_BIT
        | ((phys_col & 0xff) << 1)
        | ((phys_row & 0xff) << 9)
        | (if rendered_this_frame {
            VSM_PAGE_RENDERED_THIS_FRAME_BIT
        } else {
            0
        })
}

/// GPU uniform descriptor for one toroidal clipmap ring (`32` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVsmClipmap {
    /// `[origin_gx, origin_gy, origin_mod_x, origin_mod_y]` in integer global page coordinates.
    pub origin_and_mod: [i32; 4],
    /// `[inv_page_world_size, page_world_size, half_extent, texel_world_size]`.
    pub scale_and_extent: [f32; 4],
}

/// GPU uniform block bound at `@group(0) @binding(12)` carrying the shared light-space transform,
/// clipmap ring descriptors, and packed toroidal virtual page table (`6,480` bytes, well within
/// WebGPU's `16,384`-byte `downlevel_defaults()` uniform buffer limit).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VsmUniforms {
    /// Maps `(world_pos, 1.0)` directly to `(light_x_m, light_y_m, ndc_z_0_to_1, 1.0)`.
    pub light_space: [[f32; 4]; 4],
    /// `xyz` = shadow-fitting camera eye in world space, `w` = perspective world-units-per-pixel
    /// per metre of distance (`2 * tan(fov_y / 2) / viewport_h`, or `0.0` for orthographic).
    pub camera_pos_scale: [f32; 4],
    /// `xyz` = normalized direction toward the sun, `w` = base receiver depth bias.
    pub light_dir_bias: [f32; 4],
    /// `[enabled (1/0), pcf_radius_texels, normal_bias_m, debug_pages (1/0)]`.
    pub params: [f32; 4],
    /// `[clipmap_levels, pages_per_clipmap, pool_cols, pool_rows]`.
    pub pool_info: [u32; 4],
    /// `[inv_atlas_w, inv_atlas_h, atlas_w, ortho_pixel_world_size]`.
    pub atlas_info: [f32; 4],
    /// Per-level toroidal clipmap descriptors (`0..clipmap_levels`).
    pub clipmaps: [GpuVsmClipmap; MAX_VSM_CLIPMAP_LEVELS as usize],
    /// Packed `u32` virtual page table (`level * P * P + ty * P + tx`), 4 entries per `vec4<u32>`.
    pub page_table: [[u32; 4]; VSM_PAGE_TABLE_VEC4S],
}

impl Default for VsmUniforms {
    fn default() -> Self {
        Self::zeroed()
    }
}

const _: () = assert!(std::mem::size_of::<GpuVsmClipmap>() == 32);
const _: () = assert!(std::mem::size_of::<VsmUniforms>() == 6480);
const _: () = assert!(std::mem::size_of::<VsmUniforms>() <= 16_384);
const _: () = assert!(std::mem::size_of::<VsmUniforms>().is_multiple_of(16));

/// Macro expanding to the WGSL Virtual Shadow Map PCF lookup and debug page-overlay source string
/// so [`crate::mesh::shadow_wgsl`] can splice it into `SHADOW_SAMPLING_WGSL` at compile time.
macro_rules! vsm_sampling_wgsl {
    () => {
        r#"
struct GpuVsmClipmap {
    origin_and_mod: vec4<i32>,
    scale_and_extent: vec4<f32>,
};

struct VsmUniforms {
    light_space: mat4x4<f32>,
    camera_pos_scale: vec4<f32>,
    light_dir_bias: vec4<f32>,
    params: vec4<f32>,
    pool_info: vec4<u32>,
    atlas_info: vec4<f32>,
    clipmaps: array<GpuVsmClipmap, 6>,
    page_table: array<vec4<u32>, 384>,
};

@group(0) @binding(12) var<uniform> vsm: VsmUniforms;

const VSM_GUARD_TEXELS: f32 = 4.0;
const VSM_INNER_TEXELS: f32 = 120.0;
const VSM_TILE_TEXELS: f32 = 128.0;

fn vsm_load_page_entry(vpage: u32) -> u32 {
    let clamped = min(vpage, 1535u);
    return vsm.page_table[clamped >> 2u][clamped & 3u];
}

struct VsmPageHit {
    found: bool,
    level: u32,
    entry: u32,
    frac_xy: vec2<f32>,
    win_uv: vec2<f32>,
    ndc_z: f32,
};

fn vsm_try_level(
    lv: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    ndotl: f32,
) -> VsmPageHit {
    var miss: VsmPageHit;
    miss.found = false;
    miss.level = lv;
    miss.entry = 0u;
    miss.frac_xy = vec2<f32>(0.0);
    miss.win_uv = vec2<f32>(0.5);
    miss.ndc_z = 0.0;

    let levels = vsm.pool_info.x;
    let pages_u = vsm.pool_info.y;
    if lv >= levels || pages_u == 0u {
        return miss;
    }
    let cm = vsm.clipmaps[lv];
    let inv_page = cm.scale_and_extent.x;
    if inv_page <= 0.0 {
        return miss;
    }
    let texel_world = cm.scale_and_extent.w;
    let n_off = max(vsm.params.z * (1.0 + 0.35 * f32(lv)), texel_world * 0.85)
        * (1.0 - 0.5 * ndotl);
    let offset_pos = world_pos + geom_n * n_off;
    let ls = (vsm.light_space * vec4<f32>(offset_pos, 1.0)).xyz;
    if ls.z < 0.0 {
        miss.ndc_z = -1.0;
        return miss;
    }
    let page_f = ls.xy * inv_page;
    let page_fl = floor(page_f);
    let gx = i32(page_fl.x);
    let gy = i32(page_fl.y);
    let rel_x = gx - cm.origin_and_mod.x;
    let rel_y = gy - cm.origin_and_mod.y;
    let pages_i = i32(pages_u);
    if rel_x < 0 || rel_x >= pages_i || rel_y < 0 || rel_y >= pages_i {
        return miss;
    }
    let frac_xy = page_f - page_fl;
    let win_uv = (vec2<f32>(f32(rel_x), f32(rel_y)) + frac_xy) / f32(pages_u);
    if win_uv.x < 0.01 || win_uv.x > 0.99 || win_uv.y < 0.01 || win_uv.y > 0.99 {
        return miss;
    }
    let tx = (u32(rel_x) + u32(cm.origin_and_mod.z)) % pages_u;
    let ty = (u32(rel_y) + u32(cm.origin_and_mod.w)) % pages_u;
    let vpage = lv * (pages_u * pages_u) + ty * pages_u + tx;
    let entry = vsm_load_page_entry(vpage);
    if (entry & 1u) == 0u {
        return miss;
    }
    var hit: VsmPageHit;
    hit.found = true;
    hit.level = lv;
    hit.entry = entry;
    hit.frac_xy = frac_xy;
    hit.win_uv = win_uv;
    hit.ndc_z = ls.z;
    return hit;
}

fn vsm_sample_hit_pcf(
    hit: VsmPageHit,
    ndotl: f32,
    cs: vec2<f32>,
) -> f32 {
    let phys_col = f32((hit.entry >> 1u) & 0xffu);
    let phys_row = f32((hit.entry >> 9u) & 0xffu);
    let inv_atlas = vsm.atlas_info.xy;
    let tile_origin_px = vec2<f32>(phys_col, phys_row) * VSM_TILE_TEXELS;
    let local_px = vec2<f32>(
        VSM_GUARD_TEXELS + hit.frac_xy.x * VSM_INNER_TEXELS,
        VSM_GUARD_TEXELS + (1.0 - hit.frac_xy.y) * VSM_INNER_TEXELS,
    );
    let base_uv = (tile_origin_px + local_px) * inv_atlas;
    let uv_min = (tile_origin_px + vec2<f32>(0.5)) * inv_atlas;
    let uv_max = (tile_origin_px + vec2<f32>(VSM_TILE_TEXELS - 0.5)) * inv_atlas;

    let texel0 = max(vsm.clipmaps[0].scale_and_extent.w, 1e-4);
    let level_bias_scale = max(vsm.clipmaps[hit.level].scale_and_extent.w / texel0, 1.0);
    let slope_bias = vsm.light_dir_bias.w * level_bias_scale * (1.0 + 1.5 * (1.0 - ndotl));
    let ref_depth = clamp(hit.ndc_z - slope_bias, 0.0, 1.0);

    let r_tex = vsm.params.y;
    if r_tex <= 0.05 {
        return textureSampleCompareLevel(
            shadow_atlas,
            shadow_sampler,
            clamp(base_uv, uv_min, uv_max),
            ref_depth,
        );
    }

    let rad_uv = r_tex * inv_atlas;
    let ux = vec2<f32>(cs.x * rad_uv.x, cs.y * rad_uv.y);
    let uy = vec2<f32>(-cs.y * rad_uv.x, cs.x * rad_uv.y);

    let tap1 = clamp(base_uv - 0.7071 * ux + 0.2929 * uy, uv_min, uv_max);
    let tap2 = clamp(base_uv + 0.2588 * ux + 0.9659 * uy, uv_min, uv_max);
    let tap3 = clamp(base_uv + 0.8660 * ux - 0.1500 * uy, uv_min, uv_max);
    let tap4 = clamp(base_uv - 0.2929 * ux - 0.8485 * uy, uv_min, uv_max);
    let sum4 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap1, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap2, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap3, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap4, ref_depth);
    if sum4 <= 0.0 || sum4 >= 4.0 {
        return sum4 * 0.25;
    }

    let tap0 = clamp(base_uv, uv_min, uv_max);
    let tap5 = clamp(base_uv - 0.3827 * ux + 0.7239 * uy, uv_min, uv_max);
    let tap6 = clamp(base_uv + 0.5412 * ux + 0.3827 * uy, uv_min, uv_max);
    let tap7 = clamp(base_uv + 0.3536 * ux - 0.6830 * uy, uv_min, uv_max);
    let tap8 = clamp(base_uv - 0.8365 * ux - 0.3536 * uy, uv_min, uv_max);
    let sum = sum4
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap0, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap5, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap6, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap7, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap8, ref_depth);
    return sum * (1.0 / 9.0);
}

fn vsm_desired_footprint_lod(world_pos: vec3<f32>) -> f32 {
    let cam_dist = length(world_pos - vsm.camera_pos_scale.xyz);
    let px_world = max(cam_dist * vsm.camera_pos_scale.w, vsm.atlas_info.w);
    let texel0 = max(vsm.clipmaps[0].scale_and_extent.w, 1e-5);
    return max(log2(max(px_world / (texel0 * 1.15), 1.0)), 0.0);
}

fn sample_vsm_shadow_pcf(
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    frag_xy: vec2<f32>,
) -> f32 {
    if vsm.params.x < 0.5 {
        return 1.0;
    }
    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let levels = min(vsm.pool_info.x, 6u);
    if levels == 0u {
        return 1.0;
    }
    let ndotl = min(raw_ndotl, 1.0);
    let footprint_lod = vsm_desired_footprint_lod(world_pos);
    let start_lv = min(u32(floor(footprint_lod)), levels - 1u);

    var primary: VsmPageHit;
    primary.found = false;
    for (var lv: u32 = start_lv; lv < levels; lv = lv + 1u) {
        let h = vsm_try_level(lv, world_pos, geom_n, ndotl);
        if h.ndc_z < 0.0 {
            return 1.0;
        }
        if h.found {
            primary = h;
            break;
        }
    }
    if !primary.found {
        return 1.0;
    }

    let px = floor(frag_xy);
    let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
    let angle = ign * TAU;
    let cs = vec2<f32>(cos(angle), sin(angle));
    let s0 = vsm_sample_hit_pcf(primary, ndotl, cs);

    let lod_frac = clamp(footprint_lod - f32(primary.level), 0.0, 1.0);
    let lod_blend = smoothstep(0.76, 1.0, lod_frac);
    let edge_dist = min(
        min(primary.win_uv.x, 1.0 - primary.win_uv.x),
        min(primary.win_uv.y, 1.0 - primary.win_uv.y),
    );
    let edge_blend = 1.0 - smoothstep(0.02, 0.13, edge_dist);
    let blend = max(lod_blend, edge_blend);
    if blend > 0.002 && primary.level + 1u < levels {
        let secondary = vsm_try_level(primary.level + 1u, world_pos, geom_n, ndotl);
        if secondary.found {
            let s1 = vsm_sample_hit_pcf(secondary, ndotl, cs);
            return mix(s0, s1, blend);
        }
    }
    return s0;
}

fn vsm_level_debug_color(lv: u32) -> vec3<f32> {
    switch lv {
        case 0u: { return vec3<f32>(0.06, 0.85, 0.50); }
        case 1u: { return vec3<f32>(0.12, 0.54, 0.98); }
        case 2u: { return vec3<f32>(0.96, 0.68, 0.10); }
        case 3u: { return vec3<f32>(0.64, 0.24, 0.94); }
        case 4u: { return vec3<f32>(0.92, 0.20, 0.34); }
        default: { return vec3<f32>(0.42, 0.80, 0.86); }
    }
}

fn apply_vsm_debug_overlay(lo: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    if vsm.params.w < 0.5 || vsm.params.x < 0.5 {
        return lo;
    }
    let levels = min(vsm.pool_info.x, 6u);
    if levels == 0u {
        return lo;
    }
    let footprint_lod = vsm_desired_footprint_lod(world_pos);
    let start_lv = min(u32(floor(footprint_lod)), levels - 1u);
    let sun_dir = normalize(vsm.light_dir_bias.xyz);
    var hit: VsmPageHit;
    hit.found = false;
    for (var lv: u32 = start_lv; lv < levels; lv = lv + 1u) {
        let cand = vsm_try_level(lv, world_pos, sun_dir, 1.0);
        if cand.found {
            hit = cand;
            break;
        }
    }
    if !hit.found {
        return lo;
    }
    let level_col = vsm_level_debug_color(hit.level);
    let was_rendered = (hit.entry & 0x20000u) != 0u;
    let page_edge = min(
        min(hit.frac_xy.x, 1.0 - hit.frac_xy.x),
        min(hit.frac_xy.y, 1.0 - hit.frac_xy.y),
    );
    let luma = dot(lo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let base_surface = mix(vec3<f32>(luma), lo, 0.38);
    var tinted = mix(base_surface, base_surface * 0.42 + level_col * (0.38 + 0.65 * luma), 0.56);
    if was_rendered {
        let dirty_border = 1.0 - smoothstep(0.016, 0.042, page_edge);
        let stripe = step(0.84, fract((hit.frac_xy.x + hit.frac_xy.y) * 6.0));
        tinted = mix(tinted, vec3<f32>(1.0, 0.42, 0.06) * (0.65 + 0.55 * luma), stripe * 0.24);
        return mix(tinted, vec3<f32>(1.0, 0.52, 0.10), dirty_border * 0.92);
    }
    let cached_border = 1.0 - smoothstep(0.009, 0.024, page_edge);
    return mix(tinted, level_col * 1.25 + vec3<f32>(0.12), cached_border * 0.72);
}
"#
    };
}

pub(crate) use vsm_sampling_wgsl;

/// WGSL Virtual Shadow Map PCF lookup and debug page-overlay helpers spliced into
/// `SHADOW_SAMPLING_WGSL` when `--features virtual-shadows` is enabled.
pub const VSM_SAMPLING_WGSL: &str = vsm_sampling_wgsl!();

/// Builds the WebGPU compute depth-buffer demand page-marking WGSL module (`1×` or MSAA
/// `Depth32Float`, zero `STORAGE_BINDING` on HDR targets, zero `textureLoad` inside `select()`).
#[cfg(feature = "compute")]
pub(crate) fn build_demand_mark_wgsl(multisampled: bool) -> String {
    let tex_ty = if multisampled {
        "texture_depth_multisampled_2d"
    } else {
        "texture_depth_2d"
    };
    format!(
        r#"
struct GpuVsmClipmap {{
    origin_and_mod: vec4<i32>,
    scale_and_extent: vec4<f32>,
}};

struct DemandUniforms {{
    inv_view_proj: mat4x4<f32>,
    light_space: mat4x4<f32>,
    camera_pos_scale: vec4<f32>,
    dims_and_pool: vec4<u32>,
    extra: vec4<f32>,
    clipmaps: array<GpuVsmClipmap, 6>,
}};

@group(0) @binding(0) var<uniform> u: DemandUniforms;
@group(0) @binding(1) var depth_tex: {tex_ty};
@group(0) @binding(2) var<storage, read_write> demand_words: array<atomic<u32>, 48>;

var<workgroup> wg_words: array<atomic<u32>, 48>;

fn mark_level_page(lv: u32, ls_xy: vec2<f32>, pages_u: u32) -> bool {{
    let cm = u.clipmaps[lv];
    let inv_page = cm.scale_and_extent.x;
    if inv_page <= 0.0 {{
        return false;
    }}
    let page_f = ls_xy * inv_page;
    let page_fl = floor(page_f);
    let rel_x = i32(page_fl.x) - cm.origin_and_mod.x;
    let rel_y = i32(page_fl.y) - cm.origin_and_mod.y;
    let pages_i = i32(pages_u);
    if rel_x < 0 || rel_x >= pages_i || rel_y < 0 || rel_y >= pages_i {{
        return false;
    }}
    let frac_xy = page_f - page_fl;
    let win_uv = (vec2<f32>(f32(rel_x), f32(rel_y)) + frac_xy) / f32(pages_u);
    if win_uv.x < 0.01 || win_uv.x > 0.99 || win_uv.y < 0.01 || win_uv.y > 0.99 {{
        return false;
    }}
    let tx = (u32(rel_x) + u32(cm.origin_and_mod.z)) % pages_u;
    let ty = (u32(rel_y) + u32(cm.origin_and_mod.w)) % pages_u;
    let vpage = lv * (pages_u * pages_u) + ty * pages_u + tx;
    if vpage < 1536u {{
        atomicOr(&wg_words[vpage >> 5u], 1u << (vpage & 31u));
    }}
    let edge_dist = min(min(win_uv.x, 1.0 - win_uv.x), min(win_uv.y, 1.0 - win_uv.y));
    if edge_dist < 0.14 && lv + 1u < u.dims_and_pool.z {{
        let cm1 = u.clipmaps[lv + 1u];
        let pf1 = ls_xy * cm1.scale_and_extent.x;
        let pfl1 = floor(pf1);
        let rx1 = i32(pfl1.x) - cm1.origin_and_mod.x;
        let ry1 = i32(pfl1.y) - cm1.origin_and_mod.y;
        if rx1 >= 0 && rx1 < pages_i && ry1 >= 0 && ry1 < pages_i {{
            let tx1 = (u32(rx1) + u32(cm1.origin_and_mod.z)) % pages_u;
            let ty1 = (u32(ry1) + u32(cm1.origin_and_mod.w)) % pages_u;
            let vp1 = (lv + 1u) * (pages_u * pages_u) + ty1 * pages_u + tx1;
            if vp1 < 1536u {{
                atomicOr(&wg_words[vp1 >> 5u], 1u << (vp1 & 31u));
            }}
        }}
    }}
    return true;
}}

@compute @workgroup_size(8, 8, 1)
fn cs_vsm_mark_pages(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {{
    if lid < 48u {{
        atomicStore(&wg_words[lid], 0u);
    }}
    workgroupBarrier();

    let px_u = gid.xy * 2u;
    let w = u.dims_and_pool.x;
    let h = u.dims_and_pool.y;
    if px_u.x < w && px_u.y < h {{
        let px = vec2<i32>(i32(px_u.x), i32(px_u.y));
        let depth = textureLoad(depth_tex, px, 0);
        if depth < 0.99999 {{
            let uv = (vec2<f32>(f32(px_u.x) + 0.5, f32(px_u.y) + 0.5))
                / vec2<f32>(f32(max(w, 1u)), f32(max(h, 1u)));
            let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
            let wh = u.inv_view_proj * ndc;
            let inv_w = 1.0 / select(wh.w, 1e-6, abs(wh.w) < 1e-6);
            let world_pos = wh.xyz * inv_w;

            let levels = min(u.dims_and_pool.z, 6u);
            let pages_u = u.dims_and_pool.w;
            if levels > 0u && pages_u > 0u {{
                let cam_dist = length(world_pos - u.camera_pos_scale.xyz);
                let px_world = max(cam_dist * u.camera_pos_scale.w, u.extra.x);
                let texel0 = max(u.clipmaps[0].scale_and_extent.w, 1e-5);
                let footprint_lod = max(log2(max(px_world / (texel0 * 1.15), 1.0)), 0.0);
                let start_lv = min(u32(floor(footprint_lod)), levels - 1u);
                let ls = (u.light_space * vec4<f32>(world_pos, 1.0)).xyz;
                for (var lv: u32 = start_lv; lv < levels; lv = lv + 1u) {{
                    if mark_level_page(lv, ls.xy, pages_u) {{
                        if (footprint_lod - f32(lv)) > 0.74 && (lv + 1u) < levels {{
                            _ = mark_level_page(lv + 1u, ls.xy, pages_u);
                        }}
                        break;
                    }}
                }}
            }}
        }}
    }}

    workgroupBarrier();
    if lid < 48u {{
        let bits = atomicLoad(&wg_words[lid]);
        if bits != 0u {{
            atomicOr(&demand_words[lid], bits);
        }}
    }}
}}
"#
    )
}
