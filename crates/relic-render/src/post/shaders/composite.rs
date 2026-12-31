//! Specialized WGSL tone-mapping composite shaders for [`crate::post::EffectComposer`].
//!
//! Generating a lean fragment shader per [`CompositeKey`] eliminates dead texture fetches
//! (`ao_tex`, `bloom_tex`, `ao_depth_tex`, `depth_tex`), skips full-screen `2×2` bilateral AO/VBGI
//! upsampling when native-resolution SSAO or HDR-folded AO is active, and strips unused
//! tone-mapping operators and film-grain/vignette SFU math to minimize VGPR pressure.

use crate::post::config::{PostProcessConfig, ToneMapping};
use crate::post::film::FILM_WGSL;

use super::{FULLSCREEN_VS_WGSL, MULTI_BOUNCE_AO_WGSL, VBGI_RECEIVER_WGSL};

pub(in crate::post) const COMPOSITE_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(6) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

pub(in crate::post) const COMPOSITE_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(6) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

/// Ambient-occlusion sampling path specialized into a composite pipeline variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::post) enum CompositeAoMode {
    /// Ambient occlusion is off or was already folded into HDR before TAA / SSR / DoF.
    Off,
    /// Native-resolution SSAO (`1` bilinear `R8Unorm` fetch, zero depth reads).
    FullSsao { multi_bounce: bool },
    /// Half- or quarter-resolution SSAO (`2×2` depth-aware bilateral upsample).
    BilateralSsao { multi_bounce: bool },
    /// Visibility-Bitmask SSGI (`Rgba16Float` indirect bounce + AO).
    Vbgi { bilateral: bool, multi_bounce: bool },
}

/// Finite specialization key for [`crate::post::composite::CompositePipelines`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::post) struct CompositeKey {
    pub(in crate::post) tone_mapping: ToneMapping,
    pub(in crate::post) ao_mode: CompositeAoMode,
    pub(in crate::post) bloom: bool,
    pub(in crate::post) write_luma: bool,
    pub(in crate::post) vignette: bool,
    pub(in crate::post) grain: bool,
}

impl CompositeKey {
    /// Builds the exact specialization key for a frame's active composite inputs.
    pub(in crate::post) fn new(
        config: &PostProcessConfig,
        apply_ao: bool,
        apply_bloom: bool,
        write_luma: bool,
    ) -> Self {
        let ao_mode = if !apply_ao {
            CompositeAoMode::Off
        } else if config.ssao.vbgi {
            CompositeAoMode::Vbgi {
                bilateral: config.ssao.is_downsampled(),
                multi_bounce: config.ssao.multi_bounce,
            }
        } else if config.ssao.is_downsampled() {
            CompositeAoMode::BilateralSsao {
                multi_bounce: config.ssao.multi_bounce,
            }
        } else {
            CompositeAoMode::FullSsao {
                multi_bounce: config.ssao.multi_bounce,
            }
        };
        Self {
            tone_mapping: config.tone_mapping,
            ao_mode,
            bloom: apply_bloom,
            write_luma,
            vignette: config.vignette.active(),
            grain: config.film_grain.active(),
        }
    }

    /// Predicts the active composite key for pipeline pre-warming from `config`. `passes_active`
    /// says whether a [`crate::post::RenderPassHook`] runs.
    pub(in crate::post) fn predicted(
        config: &PostProcessConfig,
        froxel_active: bool,
        rc_active: bool,
        passes_active: bool,
    ) -> Self {
        let run_ssao = config.ssao.active();
        let hdr_folds_ao = config.contact_shadows.active()
            || config.ssao.bent_normals_active()
            || rc_active
            || passes_active
            || config.ssr.active()
            || config.light_shafts.active()
            || froxel_active
            || config.bokeh.active()
            || config.temporal_active();
        let apply_ao = run_ssao && !hdr_folds_ao;
        let apply_bloom = config.bloom.enabled && config.bloom.intensity > 0.0;
        let write_luma = config.fxaa_active() || config.smaa_active();
        Self::new(config, apply_ao, apply_bloom, write_luma)
    }
}

const COMPOSITE_UNIFORMS_WGSL: &str = r#"
struct CompositeUniforms {
    params: vec4<f32>,
    mode: vec4<f32>,
    vignette: vec4<f32>,
    grain: vec4<f32>,
    seed: vec4<u32>,
    depth_proj: vec4<f32>,
    viewport: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var hdr_tex: texture_2d<f32>;
"#;

const BILATERAL_SSAO_HELPER_WGSL: &str = r#"
const LOG2_E_COMP: f32 = 1.44269504;

fn unpack_ao_depth(texel: vec4<f32>) -> f32 {
    let channels = floor(texel.gba * 255.0 + vec3<f32>(0.5));
    return dot(channels, vec3<f32>(1.0 / 256.0, 1.0 / 65536.0, 1.0 / 16777216.0));
}

fn composite_view_z(depth: f32) -> f32 {
    let vz = depth * u.depth_proj.x + u.depth_proj.y;
    let vw = depth * u.depth_proj.z + u.depth_proj.w;
    return vz / max(vw, 1e-6);
}

fn bilateral_upsample_ao(uv: vec2<f32>, d_full: f32) -> f32 {
    let z_full = composite_view_z(d_full);
    let ao_dims = max(vec2<i32>(textureDimensions(ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims - vec2<i32>(1);
    let f = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base_f = floor(f);
    let base = vec2<i32>(base_f);
    let frac = clamp(f - base_f, vec2<f32>(0.0), vec2<f32>(1.0));
    let neg_inv_sigma_log2 = -min(u.mode.w, 1.0 / max(0.025 * abs(z_full), 1e-4)) * LOG2_E_COMP;

    let p00 = clamp(base, vec2<i32>(0), max_ao);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_ao);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_ao);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_ao);

    let d4 = vec4<f32>(
        unpack_ao_depth(textureLoad(ao_depth_tex, p00, 0)),
        unpack_ao_depth(textureLoad(ao_depth_tex, p10, 0)),
        unpack_ao_depth(textureLoad(ao_depth_tex, p01, 0)),
        unpack_ao_depth(textureLoad(ao_depth_tex, p11, 0)),
    );
    let ao4 = vec4<f32>(
        textureLoad(ao_tex, p00, 0).r,
        textureLoad(ao_tex, p10, 0).r,
        textureLoad(ao_tex, p01, 0).r,
        textureLoad(ao_tex, p11, 0).r,
    );
    let z4 = (d4 * u.depth_proj.x + vec4<f32>(u.depth_proj.y))
        / max(d4 * u.depth_proj.z + vec4<f32>(u.depth_proj.w), vec4<f32>(1e-6));
    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let bilin4 = vec4<f32>(wx0 * wy0, frac.x * wy0, wx0 * frac.y, frac.x * frac.y);
    let w4 = select(
        vec4<f32>(0.0),
        bilin4 * exp2(max(abs(z4 - vec4<f32>(z_full)) * neg_inv_sigma_log2, vec4<f32>(-24.0))),
        d4 < vec4<f32>(0.99999),
    );
    let sum_w = dot(w4, vec4<f32>(1.0));
    return select(dot(ao4, bilin4), dot(ao4, w4) / max(sum_w, 1e-5), sum_w > 1e-5);
}
"#;

const BILATERAL_VBGI_HELPER_WGSL: &str = r#"
const LOG2_E_COMP: f32 = 1.44269504;

fn composite_view_z(depth: f32) -> f32 {
    let vz = depth * u.depth_proj.x + u.depth_proj.y;
    let vw = depth * u.depth_proj.z + u.depth_proj.w;
    return vz / max(vw, 1e-6);
}

fn bilateral_upsample_vbgi(uv: vec2<f32>, d_full: f32) -> vec4<f32> {
    let z_full = composite_view_z(d_full);
    let ao_dims = max(vec2<i32>(textureDimensions(ao_tex)), vec2<i32>(1));
    let max_ao = ao_dims - vec2<i32>(1);
    let f = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base_f = floor(f);
    let base = vec2<i32>(base_f);
    let frac = clamp(f - base_f, vec2<f32>(0.0), vec2<f32>(1.0));
    let neg_inv_sigma_log2 = -min(u.mode.w, 1.0 / max(0.025 * abs(z_full), 1e-4)) * LOG2_E_COMP;

    let p00 = clamp(base, vec2<i32>(0), max_ao);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_ao);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_ao);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_ao);

    let nd00 = textureLoad(ao_depth_tex, p00, 0);
    let nd10 = textureLoad(ao_depth_tex, p10, 0);
    let nd01 = textureLoad(ao_depth_tex, p01, 0);
    let nd11 = textureLoad(ao_depth_tex, p11, 0);

    let valid = vec4<bool>(
        nd00.w < -1e-4,
        nd10.w < -1e-4,
        nd01.w < -1e-4,
        nd11.w < -1e-4,
    );
    let dz4 = abs(vec4<f32>(nd00.w, nd10.w, nd01.w, nd11.w) - vec4<f32>(z_full));
    let masked_dz = select(vec4<f32>(1e9), dz4, valid);

    var best_dz = masked_dz.x;
    var n_ref = nd00.xyz;
    if masked_dz.y < best_dz {
        best_dz = masked_dz.y;
        n_ref = nd10.xyz;
    }
    if masked_dz.z < best_dz {
        best_dz = masked_dz.z;
        n_ref = nd01.xyz;
    }
    if masked_dz.w < best_dz {
        best_dz = masked_dz.w;
        n_ref = nd11.xyz;
    }
    let has_ref = best_dz < 1e8;

    let dn4 = clamp(
        vec4<f32>(
            dot(nd00.xyz, n_ref),
            dot(nd10.xyz, n_ref),
            dot(nd01.xyz, n_ref),
            dot(nd11.xyz, n_ref),
        ),
        vec4<f32>(0.0),
        vec4<f32>(1.0),
    );
    let dn2 = dn4 * dn4;
    let w_norm = select(vec4<f32>(1.0), dn2 * dn2, has_ref);

    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let bilin4 = vec4<f32>(wx0 * wy0, frac.x * wy0, wx0 * frac.y, frac.x * frac.y);
    let w_depth = exp2(max(dz4 * neg_inv_sigma_log2, vec4<f32>(-24.0)));
    let w4 = select(vec4<f32>(0.0), bilin4 * w_depth * w_norm, valid);

    let v00 = textureLoad(ao_tex, p00, 0);
    let v10 = textureLoad(ao_tex, p10, 0);
    let v01 = textureLoad(ao_tex, p01, 0);
    let v11 = textureLoad(ao_tex, p11, 0);

    let sum_val = v00 * w4.x + v10 * w4.y + v01 * w4.z + v11 * w4.w;
    let plain_val = v00 * bilin4.x + v10 * bilin4.y + v01 * bilin4.z + v11 * bilin4.w;
    let sum_w = dot(w4, vec4<f32>(1.0));
    return select(plain_val, sum_val / max(sum_w, 1e-5), sum_w > 1e-5);
}
"#;

const TONEMAP_ACES_WGSL: &str = r#"
// Stephen Hill's RRT + ODT fitted ACES Filmic curve (explicit row dot products preserve D65 white).
fn tonemap_aces(c: vec3<f32>) -> vec3<f32> {
    let ap1 = vec3<f32>(
        dot(c, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(c, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(c, vec3<f32>(0.02840, 0.13383, 0.83777)),
    );
    let a = ap1 * (ap1 + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = ap1 * (0.983729 * ap1 + vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    let v = a / b;
    let out = vec3<f32>(
        dot(v, vec3<f32>( 1.60475, -0.53108, -0.07367)),
        dot(v, vec3<f32>(-0.10208,  1.10813, -0.00605)),
        dot(v, vec3<f32>(-0.00327, -0.07276,  1.07602)),
    );
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}
"#;

pub(crate) const TONEMAP_AGX_WGSL: &str = r#"
// Troy Sobotka / Benjamin Wrensch AgX minimal display transform (Horner-form polynomial).
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    return (((((15.5 * x - vec3<f32>(40.14)) * x + vec3<f32>(31.96)) * x - vec3<f32>(6.868)) * x + vec3<f32>(0.4298)) * x + vec3<f32>(0.1191)) * x - vec3<f32>(0.00232);
}

fn tonemap_agx(c: vec3<f32>) -> vec3<f32> {
    let inset = max(
        vec3<f32>(
            dot(c, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
            dot(c, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
            dot(c, vec3<f32>(0.04237565, 0.07843360, 0.87914297)),
        ),
        vec3<f32>(1e-10),
    );
    // `min_ev = -12.47393`, `max_ev = 4.026069`, `1 / (max_ev - min_ev) = 1 / 16.499999`.
    let inv_ev_span = 0.060606064;
    let ev_bias = 0.7559958;
    let ev = clamp(log2(inset) * inv_ev_span + vec3<f32>(ev_bias), vec3<f32>(0.0), vec3<f32>(1.0));
    let curved = agx_contrast(ev);
    let outset = clamp(
        vec3<f32>(
            dot(curved, vec3<f32>( 1.19687901, -0.09802088, -0.09902974)),
            dot(curved, vec3<f32>(-0.05289685,  1.15190313, -0.09896118)),
            dot(curved, vec3<f32>(-0.05297164, -0.09804345,  1.15107367)),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return pow(outset, vec3<f32>(2.2));
}
"#;

const TONEMAP_PBR_NEUTRAL_WGSL: &str = r#"
// Official Khronos PBR Neutral tone-mapping operator (linear Rec. 709 -> linear Rec. 709 [0..1]).
fn tonemap_pbr_neutral(c: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;

    let x = min(c.r, min(c.g, c.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = c - vec3<f32>(offset);

    let peak = max(color.r, max(color.g, color.b));
    if peak < start_compression {
        return max(color, vec3<f32>(0.0));
    }

    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;

    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}
"#;

/// Assembles a minimal, branch-free WGSL shader module tailored to `key`.
pub(in crate::post) fn build_composite_wgsl(key: CompositeKey, multisampled: bool) -> String {
    let mut src = String::with_capacity(3072);
    src.push_str(FULLSCREEN_VS_WGSL);
    src.push('\n');
    src.push_str(COMPOSITE_UNIFORMS_WGSL);

    if key.ao_mode != CompositeAoMode::Off {
        src.push_str("@group(0) @binding(3) var ao_tex: texture_2d<f32>;\n");
    }
    if key.bloom {
        src.push_str("@group(0) @binding(4) var bloom_tex: texture_2d<f32>;\n");
    }
    if matches!(
        key.ao_mode,
        CompositeAoMode::BilateralSsao { .. }
            | CompositeAoMode::Vbgi {
                bilateral: true,
                ..
            }
    ) {
        src.push_str("@group(0) @binding(5) var ao_depth_tex: texture_2d<f32>;\n");
    }
    if matches!(
        key.ao_mode,
        CompositeAoMode::BilateralSsao { .. } | CompositeAoMode::Vbgi { .. }
    ) {
        src.push_str(if multisampled {
            COMPOSITE_DEPTH_MSAA_DECL
        } else {
            COMPOSITE_DEPTH_1X_DECL
        });
    }

    if matches!(
        key.ao_mode,
        CompositeAoMode::FullSsao { multi_bounce: true }
            | CompositeAoMode::BilateralSsao { multi_bounce: true }
            | CompositeAoMode::Vbgi {
                multi_bounce: true,
                ..
            }
    ) {
        src.push_str(MULTI_BOUNCE_AO_WGSL);
    }
    if matches!(key.ao_mode, CompositeAoMode::Vbgi { .. }) {
        src.push_str(VBGI_RECEIVER_WGSL);
    }
    if matches!(key.ao_mode, CompositeAoMode::BilateralSsao { .. }) {
        src.push_str(BILATERAL_SSAO_HELPER_WGSL);
    } else if matches!(
        key.ao_mode,
        CompositeAoMode::Vbgi {
            bilateral: true,
            ..
        }
    ) {
        src.push_str(BILATERAL_VBGI_HELPER_WGSL);
    }

    if key.vignette || key.grain {
        src.push_str(FILM_WGSL);
    }

    match key.tone_mapping {
        ToneMapping::Aces => src.push_str(TONEMAP_ACES_WGSL),
        ToneMapping::AgX => src.push_str(TONEMAP_AGX_WGSL),
        ToneMapping::PbrNeutral => src.push_str(TONEMAP_PBR_NEUTRAL_WGSL),
        ToneMapping::None | ToneMapping::Reinhard => {}
    }

    src.push_str("\n@fragment\nfn fs_composite(in: FsOut) -> @location(0) vec4<f32> {\n");
    src.push_str(
        "    var hdr = max(textureSample(hdr_tex, lin_sampler, in.uv).rgb, vec3<f32>(0.0));\n",
    );

    // Sample uniform-control-flow textures upfront before any depth early-checks.
    if matches!(key.ao_mode, CompositeAoMode::FullSsao { .. }) {
        src.push_str("    let ao_val = textureSample(ao_tex, lin_sampler, in.uv).r;\n");
    } else if matches!(
        key.ao_mode,
        CompositeAoMode::Vbgi {
            bilateral: false,
            ..
        }
    ) {
        src.push_str("    let vbgi_sample = textureSample(ao_tex, lin_sampler, in.uv);\n");
    }
    if key.bloom {
        src.push_str("    let bloom_sample = textureSample(bloom_tex, lin_sampler, in.uv).rgb;\n");
    }

    match key.ao_mode {
        CompositeAoMode::Off => {}
        CompositeAoMode::FullSsao { multi_bounce } => {
            src.push_str(
                "    let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));\n\
                 \x20   let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);\n",
            );
            if multi_bounce {
                src.push_str(
                    "    let ao_rgb = multi_bounce_ao(ao_val, estimate_hdr_albedo(hdr));\n\
                     \x20   hdr = hdr * mix(ao_rgb, vec3<f32>(1.0), shield);\n",
                );
            } else {
                src.push_str("    hdr = hdr * mix(ao_val, 1.0, shield);\n");
            }
        }
        CompositeAoMode::BilateralSsao { multi_bounce } => {
            src.push_str(
                "    let full_dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));\n\
                 \x20   let px = clamp(vec2<i32>(in.uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));\n\
                 \x20   let d_full = load_depth(px);\n\
                 \x20   if d_full < 0.99999 {\n\
                 \x20       let ao_val = bilateral_upsample_ao(in.uv, d_full);\n\
                 \x20       let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));\n\
                 \x20       let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);\n",
            );
            if multi_bounce {
                src.push_str(
                    "        let ao_rgb = multi_bounce_ao(ao_val, estimate_hdr_albedo(hdr));\n\
                     \x20       hdr = hdr * mix(ao_rgb, vec3<f32>(1.0), shield);\n",
                );
            } else {
                src.push_str("        hdr = hdr * mix(ao_val, 1.0, shield);\n");
            }
            src.push_str("    }\n");
        }
        CompositeAoMode::Vbgi {
            bilateral,
            multi_bounce,
        } => {
            src.push_str(
                "    let full_dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));\n\
                 \x20   let px = clamp(vec2<i32>(in.uv * u.viewport.xy), vec2<i32>(0), full_dims - vec2<i32>(1));\n\
                 \x20   let d_full = load_depth(px);\n\
                 \x20   if d_full < 0.99999 {\n",
            );
            if bilateral {
                src.push_str("        let vbgi_val = bilateral_upsample_vbgi(in.uv, d_full);\n");
            } else {
                src.push_str("        let vbgi_val = vbgi_sample;\n");
            }
            src.push_str(
                "        let ao_val = clamp(vbgi_val.a, 0.0, 1.0);\n\
                 \x20       let gi_rgb = max(vbgi_val.rgb, vec3<f32>(0.0));\n\
                 \x20       let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));\n\
                 \x20       let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);\n\
                 \x20       let bounce = vbgi_receiver_albedo(hdr) * gi_rgb * max(u.grain.z, 0.0);\n",
            );
            if multi_bounce {
                src.push_str(
                    "        let ao_rgb = multi_bounce_ao(ao_val, estimate_hdr_albedo(hdr));\n\
                     \x20       hdr = hdr * mix(ao_rgb, vec3<f32>(1.0), shield) + bounce;\n",
                );
            } else {
                src.push_str("        hdr = hdr * mix(ao_val, 1.0, shield) + bounce;\n");
            }
            src.push_str("    }\n");
        }
    }

    if key.bloom {
        src.push_str("    hdr = hdr + max(bloom_sample, vec3<f32>(0.0)) * max(u.params.y, 0.0);\n");
    }

    src.push_str("    let exposed = hdr * max(u.params.x, 0.0);\n");
    match key.tone_mapping {
        ToneMapping::None => {
            src.push_str("    var ldr = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));\n");
        }
        ToneMapping::Reinhard => {
            src.push_str("    var ldr = exposed / (vec3<f32>(1.0) + exposed);\n");
        }
        ToneMapping::Aces => {
            src.push_str("    var ldr = tonemap_aces(exposed);\n");
        }
        ToneMapping::AgX => {
            src.push_str("    var ldr = tonemap_agx(exposed);\n");
        }
        ToneMapping::PbrNeutral => {
            src.push_str("    var ldr = tonemap_pbr_neutral(exposed);\n");
        }
    }

    if key.vignette {
        src.push_str("    ldr = ldr * film_vignette(in.uv, u.vignette);\n");
    }

    if key.write_luma {
        src.push_str(
            "    let out_alpha = sqrt(clamp(dot(ldr, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0));\n",
        );
    } else {
        src.push_str("    let out_alpha = 1.0;\n");
    }

    if key.grain {
        src.push_str(
            "    let noise = film_grain(in.position.xy, u.grain.y, u.seed.x) * u.grain.x;\n\
             \x20   let encoded = pow(ldr, vec3<f32>(1.0 / 2.2)) + vec3<f32>(noise);\n\
             \x20   ldr = pow(clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));\n",
        );
    }

    src.push_str("    return vec4<f32>(ldr, out_alpha);\n}\n");
    src
}
