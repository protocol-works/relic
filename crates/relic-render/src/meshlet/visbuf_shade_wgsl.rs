//! Tile-binned `16×16` deferred compute visibility-buffer shading (`cs_visbuf_shade`,
//! `--features compute`) and single-pass color + depth composite shader (`VISBUF_COMPOSITE_WGSL`).
//!
//! Eliminates `2×2` hardware rasterization quad helper-lane overdraw on dense micro-triangles:
//! each `16×16` compute workgroup pops one compacted `(tile_x, tile_y)` tile from its specialized
//! [`relic_core::MeshletMaterialClass`] queue, shades only pixels matching that class with exact
//! analytic perspective-correct barycentric screen-space partial derivatives, and stores linear /
//! tone-mapped radiance into an `Rgba16Float` surface composited into [`crate::OffscreenTarget`].

use bytemuck::{Pod, Zeroable};
use relic_core::MeshletMaterialClass;

use crate::mesh::wgsl::{
    LIGHTMAP_WGSL, MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl_custom_samples,
};

use super::visbuf_wgsl::{VISBUF_BARY_AND_MAT_WGSL, VISBUF_TYPES_WGSL, patch_lit_body_for_visbuf};

/// `32`-byte uniform block for `cs_visbuf_shade`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct VisShadeUniforms {
    /// `[width, height, 1/width, 1/height]`.
    pub viewport: [f32; 4],
    /// `[tiles_x, num_tiles, material_count, debug_mode]`.
    pub params: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<VisShadeUniforms>() == 32);

const VISBUF_COMPUTE_SAMPLES_WGSL: &str = r#"    let mat_skip = 62u;
    let albedo_sample = vec4<f32>(1.0);
    let normal_sample = vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0);
    let roughness_sample = vec4<f32>(1.0);
    let emissive_sample = vec4<f32>(1.0);
    let ao_sample = vec4<f32>(1.0);
    let lightmap_sample = LightmapSample(vec3<f32>(0.0), vec4<f32>(0.0));
    let unit_world_n = select(normalize(in.world_normal), vis_perturbed_n, use_perturbed_n);
    let dn1 = vec3<f32>(length(curve1), 0.0, 0.0);
    let dn2 = vec3<f32>(length(curve2), 0.0, 0.0);"#;

const VISBUF_COMPUTE_LIGHTMAP_WGSL: &str = r#"
struct LightmapSample {
    light: vec3<f32>,
    direction: vec4<f32>,
};

fn baked_diffuse(
    _baked: LightmapSample,
    diffuse: vec3<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    _geom_n: vec3<f32>,
) -> vec3<f32> {
    return diffuse * irradiance_volume_light(world_pos, n);
}
"#;

fn compute_common_header_wgsl() -> String {
    let mat_group_decl = r#"@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;"#;

    let vert_out_stage_io = r#"struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) physical_params: vec4<f32>,
    @location(7) @interpolate(flat) sheen_params: vec4<f32>,
    @location(8) @interpolate(flat) cutoff_thickness: vec2<f32>,
    @location(9) @interpolate(flat) volume_iridescence: vec4<f32>,
    @location(10) @interpolate(flat) aniso_film: vec4<f32>,
    @location(11) lightmap_uv: vec2<f32>,
};"#;

    let vert_out_plain = r#"struct VertOut {
    clip_pos: vec4<f32>,
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    color_metallic: vec4<f32>,
    uv: vec2<f32>,
    emissive_fog_shadow_ao: vec4<f32>,
    mat_params: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    cutoff_thickness: vec2<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_uv: vec2<f32>,
};"#;

    debug_assert!(MESH_COMMON_HEADER_WGSL.contains(mat_group_decl));
    debug_assert!(MESH_COMMON_HEADER_WGSL.contains(vert_out_stage_io));
    MESH_COMMON_HEADER_WGSL
        .replace(mat_group_decl, "")
        .replace(vert_out_stage_io, vert_out_plain)
}

/// Builds a specialized `16×16` tile-binned deferred compute shader for `class`, or the
/// tile-classified debug visualization compute shader when `class` is `None`.
pub(super) fn build_visbuf_shade_wgsl(class: Option<MeshletMaterialClass>) -> String {
    let header = compute_common_header_wgsl();
    let raw_frag = mesh_fragment_wgsl_custom_samples(true, VISBUF_COMPUTE_SAMPLES_WGSL)
        .replace(LIGHTMAP_WGSL, VISBUF_COMPUTE_LIGHTMAP_WGSL);
    let frag_body = patch_lit_body_for_visbuf(raw_frag);

    let (list_segment, class_guard_and_setup) = match class {
        Some(c) => {
            let cid = c.as_u32();
            let seg = cid + 1;
            let clearcoat_expr = match c {
                MeshletMaterialClass::OpaquePbr => "0.0",
                MeshletMaterialClass::ClearcoatMetal | MeshletMaterialClass::EmissiveDetail => {
                    "me.clearcoat"
                }
            };
            let emissive_expr = match c {
                MeshletMaterialClass::OpaquePbr | MeshletMaterialClass::ClearcoatMetal => {
                    "vec3<f32>(0.0)"
                }
                MeshletMaterialClass::EmissiveDetail => "me.emissive_rgb",
            };
            let body = format!(
                r#"    let cls = min(gpu_mat.material_class, 2u);
    if cls != {cid}u {{
        return;
    }}
    if draw_entry.debug_flags.y > 0.5 {{
        let me = eval_gpu_meshlet_material(gpu_mat, tint, surf);
        v.color_metallic = vec4<f32>(me.albedo, me.metallic);
        v.mat_params = vec4<f32>(me.roughness, base.material_params.y, 1.0, base.material_params.w);
        v.physical_params = vec4<f32>({clearcoat_expr}, me.clearcoat_roughness, 0.0, me.ior);
        v.sheen_params = base.sheen_params;
        v.emissive_fog_shadow_ao.x = 0.0;
        vis_emissive_rgb = {emissive_expr};
        vis_perturbed_n = me.perturbed_normal;
        use_perturbed_n = me.has_perturbed_normal;
    }} else {{
        v.color_metallic = vec4<f32>(base.color_metallic.rgb * tint, base.color_metallic.a);
        v.mat_params = base.material_params;
        v.physical_params = base.physical_params;
        v.sheen_params = base.sheen_params;
    }}"#
            );
            (seg, body)
        }
        None => {
            let body = r#"    let draw_dbg = u32(draw_entry.debug_flags.x + 0.5);
    let dbg_mode = select(draw_dbg, su.params.w, su.params.w != 0u);
    if dbg_mode == 2u {
        v.color_metallic = vec4<f32>(vis_debug_triangle_rgb(local_tri, pair.z, surf), 0.0);
        v.mat_params = vec4<f32>(1.0, 0.0, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = -1.0;
    } else if dbg_mode == 3u {
        let tile_linear = tile_xy.y * su.params.x + tile_xy.x;
        let tmask = tile_work[tile_linear];
        let tile_rgb = vis_debug_material_tile_rgb(px, tmask, gpu_mat.material_class, surf);
        v.color_metallic = vec4<f32>(tile_rgb, 0.0);
        v.mat_params = vec4<f32>(1.0, 0.0, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = -1.0;
    } else {
        v.color_metallic = vec4<f32>(vis_debug_cluster_rgb(surf.cluster_meta), 0.04);
        v.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        v.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        v.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        v.emissive_fog_shadow_ao.x = 0.0;
    }"#
            .to_owned();
            (4_u32, body)
        }
    };

    format!(
        r#"{header}
{VISBUF_TYPES_WGSL}
{VISBUF_BARY_AND_MAT_WGSL}
{frag_body}

struct VisShadeUniforms {{
    // [width, height, 1/width, 1/height]
    viewport: vec4<f32>,
    // [tiles_x, num_tiles, material_count, debug_mode]
    params: vec4<u32>,
}};

@group(1) @binding(0) var<uniform> su: VisShadeUniforms;
@group(1) @binding(1) var vis_tex: texture_2d<u32>;
@group(1) @binding(2) var<storage, read> arena_verts: array<RawMeshletVert>;
@group(1) @binding(3) var<storage, read> arena_indices: array<u32>;
@group(1) @binding(4) var<storage, read> vis_pairs: array<vec4<u32>>;
@group(1) @binding(5) var<storage, read> vis_instances: array<GpuMeshletInstance>;
@group(1) @binding(6) var<storage, read> vis_draws: array<VisDrawEntry>;
@group(1) @binding(7) var<storage, read> vis_materials: array<GpuMeshletMaterial>;
@group(1) @binding(8) var<storage, read> tile_work: array<u32>;
@group(1) @binding(9) var shaded_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn cs_visbuf_shade(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let num_tiles = su.params.y;
    let packed_tile = tile_work[{list_segment}u * num_tiles + wid.x];
    let tile_xy = vec2<u32>(packed_tile & 0xffffu, packed_tile >> 16u);
    let px_u = tile_xy * 16u + lid.xy;
    let vp_u = vec2<u32>(su.viewport.xy);
    if px_u.x >= vp_u.x || px_u.y >= vp_u.y {{
        return;
    }}

    let px = vec2<i32>(px_u);
    let packed = textureLoad(vis_tex, px, 0).r;
    if packed == 0u {{
        return;
    }}

    let pair_idx = (packed >> 7u) - 1u;
    let local_tri = packed & 0x7fu;
    let pair = vis_pairs[pair_idx];
    let draw_slot = pair.w & 0xffffu;
    let draw_entry = vis_draws[draw_slot];
    let inst = vis_instances[pair.z];
    let mat_count = max(su.params.z, 1u);
    let mat_idx = min(inst.material_index, mat_count - 1u);
    let gpu_mat = vis_materials[mat_idx];

    let tri_base = pair.x + local_tri * 3u;
    let rv0 = arena_verts[pair.y + arena_indices[tri_base + 0u]];
    let rv1 = arena_verts[pair.y + arena_indices[tri_base + 1u]];
    let rv2 = arena_verts[pair.y + arena_indices[tri_base + 2u]];
    let base = draw_entry.inst;
    let surf = eval_vis_barycentrics(px, su.viewport.zw, rv0, rv1, rv2, inst, base.uv_transform);

    var v: VertOut;
    v.clip_pos = vec4<f32>(vec2<f32>(px) + vec2<f32>(0.5), surf.clip_z, 1.0);
    v.world_pos = surf.world_pos;
    v.world_normal = surf.world_normal;
    v.uv = surf.uv;
    v.emissive_fog_shadow_ao = vec4<f32>(
        base.pos_emissive.w,
        base.scale_fog.w,
        base.shadow_flags.x,
        base.shadow_flags.y,
    );
    v.cutoff_thickness = vec2<f32>(base.shadow_flags.z, base.shadow_flags.w);
    v.volume_iridescence = base.volume_iridescence;
    v.aniso_film = base.aniso_film;
    v.lightmap_uv = vec2<f32>(0.0);

    let tint = vec3<f32>(inst.tint_r, inst.tint_g, inst.tint_b);
    var vis_emissive_rgb = vec3<f32>(0.0);
    var vis_perturbed_n = surf.world_normal;
    var use_perturbed_n = false;

{class_guard_and_setup}

    let front_facing = select(true, surf.signed_area > 0.0, draw_entry.mat_meta.y != 0u);
    let color = shade_visbuf_pixel(
        v,
        front_facing,
        vis_emissive_rgb,
        vis_perturbed_n,
        use_perturbed_n,
        surf.dp1,
        surf.dp2,
        surf.duv1,
        surf.duv2,
        surf.curve1,
        surf.curve2,
    );
    textureStore(shaded_out, px, color);
}}
"#
    )
}

/// Ultra-lightweight composite pass blitting tile-shaded `Rgba16Float` pixels and hardware
/// visibility-buffer depth into the main [`crate::OffscreenTarget`] render pass (`1×` or `4×` MSAA,
/// `Rgba8UnormSrgb` or `Rgba16Float`).
pub(super) const VISBUF_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(0) var vis_tex: texture_2d<u32>;
@group(0) @binding(1) var shaded_tex: texture_2d<f32>;
@group(0) @binding(2) var vis_depth_tex: texture_depth_2d;

struct CompVsOut {
    @builtin(position) position: vec4<f32>,
};

struct CompFsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_visbuf_composite(@builtin(vertex_index) vi: u32) -> CompVsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: CompVsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_visbuf_composite(in: CompVsOut) -> CompFsOut {
    let dims = vec2<i32>(textureDimensions(vis_tex, 0));
    let max_px = max(dims - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let packed = textureLoad(vis_tex, px, 0).r;
    if packed == 0u {
        discard;
    }
    var out: CompFsOut;
    out.color = textureLoad(shaded_tex, px, 0);
    out.depth = textureLoad(vis_depth_tex, px, 0);
    return out;
}
"#;
