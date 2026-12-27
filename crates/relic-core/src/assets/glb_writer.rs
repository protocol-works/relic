//! Binary buffer and JSON section serializers for [`super::GlbBuilder`].

use glam::Mat4;

use super::accessor::normalize_skin_weights;
use super::glb_export::{GlbNodeEntry, GlbTextureEntry};
use super::json::{encode_base64, fmt_json_f32, fmt_json_f32_slice, json_quote};
use super::types::{
    ImportedAlphaMode, ImportedAnimation, ImportedChannelProperty, ImportedInterpolation,
    ImportedMaterial, ImportedMesh, ImportedMorphTarget, ImportedPrimitive, ImportedSkin,
};
use super::{COMPONENT_F32, COMPONENT_U16, COMPONENT_U32, sanitize_f32};
use crate::texture::{TextureFilter, TextureWrap};

pub(super) struct GlbBinWriter {
    pub(super) bin: Vec<u8>,
    views_json: Vec<String>,
    accs_json: Vec<String>,
}

impl GlbBinWriter {
    pub(super) fn new() -> Self {
        Self {
            bin: Vec::new(),
            views_json: Vec::new(),
            accs_json: Vec::new(),
        }
    }

    fn align4(&mut self) {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
    }

    fn record_view(&mut self, offset: usize, byte_len: usize, target: Option<u32>) -> usize {
        let idx = self.views_json.len();
        let entry = match target {
            Some(t) => format!(
                "{{\"buffer\":0,\"byteOffset\":{offset},\"byteLength\":{byte_len},\"target\":{t}}}"
            ),
            None => format!("{{\"buffer\":0,\"byteOffset\":{offset},\"byteLength\":{byte_len}}}"),
        };
        self.views_json.push(entry);
        idx
    }

    fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.record_view(offset, bytes.len(), target)
    }

    fn push_view_with(
        &mut self,
        reserve_bytes: usize,
        target: Option<u32>,
        write: impl FnOnce(&mut Vec<u8>),
    ) -> usize {
        self.align4();
        let offset = self.bin.len();
        self.bin.reserve(reserve_bytes);
        write(&mut self.bin);
        let byte_len = self.bin.len() - offset;
        self.record_view(offset, byte_len, target)
    }

    fn push_acc_with_bytes(
        &mut self,
        reserve_bytes: usize,
        component_type: u32,
        count: usize,
        kind: &str,
        target: Option<u32>,
        write: impl FnOnce(&mut Vec<u8>),
    ) -> usize {
        let bv = self.push_view_with(reserve_bytes, target, write);
        let idx = self.accs_json.len();
        self.accs_json.push(format!(
            "{{\"bufferView\":{bv},\"componentType\":{component_type},\"count\":{count},\"type\":\"{kind}\"}}"
        ));
        idx
    }

    fn push_acc_f32_iter<const N: usize>(
        &mut self,
        count: usize,
        kind: &str,
        include_bounds: bool,
        target: Option<u32>,
        elems: impl IntoIterator<Item = [f32; N]>,
    ) -> usize {
        self.align4();
        let offset = self.bin.len();
        self.bin.reserve(count * N * 4);
        let mut lo = [f32::INFINITY; N];
        let mut hi = [f32::NEG_INFINITY; N];
        let mut actual_count = 0usize;
        for elem in elems {
            actual_count += 1;
            for c in 0..N {
                let val = sanitize_f32(elem[c]);
                self.bin.extend_from_slice(&val.to_le_bytes());
                if include_bounds {
                    lo[c] = lo[c].min(val);
                    hi[c] = hi[c].max(val);
                }
            }
        }
        let byte_len = self.bin.len() - offset;
        let bv = self.record_view(offset, byte_len, target);
        self.push_f32_accessor_json(
            bv,
            actual_count,
            kind,
            include_bounds.then_some((&lo[..], &hi[..])),
        )
    }

    fn push_acc_f32(
        &mut self,
        floats: &[f32],
        kind: &str,
        comps: usize,
        include_bounds: bool,
        target: Option<u32>,
    ) -> usize {
        self.align4();
        let offset = self.bin.len();
        self.bin.reserve(floats.len() * 4);
        for &v in floats {
            self.bin.extend_from_slice(&sanitize_f32(v).to_le_bytes());
        }
        let byte_len = self.bin.len() - offset;
        let bv = self.record_view(offset, byte_len, target);
        let count = floats.len().checked_div(comps).unwrap_or(0);
        if include_bounds && count > 0 && comps <= 16 {
            let mut lo = [f32::INFINITY; 16];
            let mut hi = [f32::NEG_INFINITY; 16];
            for elem in floats.chunks_exact(comps) {
                for c in 0..comps {
                    let val = sanitize_f32(elem[c]);
                    lo[c] = lo[c].min(val);
                    hi[c] = hi[c].max(val);
                }
            }
            self.push_f32_accessor_json(bv, count, kind, Some((&lo[..comps], &hi[..comps])))
        } else {
            self.push_f32_accessor_json(bv, count, kind, None)
        }
    }

    fn push_f32_accessor_json(
        &mut self,
        bv: usize,
        count: usize,
        kind: &str,
        bounds: Option<(&[f32], &[f32])>,
    ) -> usize {
        let idx = self.accs_json.len();
        if let Some((lo, hi)) = bounds
            && count > 0
        {
            self.accs_json.push(format!(
                "{{\"bufferView\":{bv},\"componentType\":{COMPONENT_F32},\"count\":{count},\"type\":\"{kind}\",\"min\":{},\"max\":{}}}",
                fmt_json_f32_slice(lo),
                fmt_json_f32_slice(hi),
            ));
        } else {
            self.accs_json.push(format!(
                "{{\"bufferView\":{bv},\"componentType\":{COMPONENT_F32},\"count\":{count},\"type\":\"{kind}\"}}"
            ));
        }
        idx
    }
}

pub(super) fn serialize_textures(
    textures: &[GlbTextureEntry],
    writer: &mut GlbBinWriter,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut images_json = Vec::with_capacity(textures.len());
    let mut samplers_json = Vec::with_capacity(textures.len());
    let mut textures_json = Vec::with_capacity(textures.len());
    for (ti, tex) in textures.iter().enumerate() {
        let bv = writer.push_view(&tex.bytes, None);
        images_json.push(format!(
            "{{\"name\":{},\"bufferView\":{bv},\"mimeType\":{}}}",
            json_quote(&tex.name),
            json_quote(&tex.mime_type),
        ));
        let wrap_code = match tex.wrap {
            TextureWrap::Repeat => 10497,
            TextureWrap::ClampToEdge => 33071,
            TextureWrap::MirrorRepeat => 33648,
        };
        let filter_code = match tex.filter {
            TextureFilter::Linear => 9729,
            TextureFilter::Nearest => 9728,
        };
        samplers_json.push(format!(
            "{{\"magFilter\":{filter_code},\"minFilter\":{filter_code},\"wrapS\":{wrap_code},\"wrapT\":{wrap_code}}}"
        ));
        textures_json.push(format!(
            "{{\"name\":{},\"sampler\":{ti},\"source\":{ti}}}",
            json_quote(&tex.name),
        ));
    }
    (images_json, samplers_json, textures_json)
}

pub(super) fn serialize_materials(materials: &[ImportedMaterial]) -> (Vec<String>, Vec<String>) {
    let mut materials_json = Vec::with_capacity(materials.len());
    let mut extensions_used: Vec<String> = Vec::new();
    for mat in materials {
        materials_json.push(serialize_material(mat, &mut extensions_used));
    }
    (materials_json, extensions_used)
}

fn serialize_material(mat: &ImportedMaterial, extensions_used: &mut Vec<String>) -> String {
    let mut pbr_fields = vec![
        format!(
            "\"baseColorFactor\":{}",
            fmt_json_f32_slice(&mat.base_color_factor)
        ),
        format!("\"metallicFactor\":{}", fmt_json_f32(mat.metallic_factor)),
        format!("\"roughnessFactor\":{}", fmt_json_f32(mat.roughness_factor)),
    ];
    if let Some(idx) = mat.base_color_texture {
        pbr_fields.push(format!("\"baseColorTexture\":{{\"index\":{idx}}}"));
    }
    if let Some(idx) = mat.metallic_roughness_texture {
        pbr_fields.push(format!("\"metallicRoughnessTexture\":{{\"index\":{idx}}}"));
    }

    // glTF caps `emissiveFactor` at 1.0; brighter emitters carry the excess as a strength.
    let emissive_strength = mat.emissive_factor.iter().fold(1.0f32, |m, &c| m.max(c));
    let alpha_str = match mat.alpha_mode {
        ImportedAlphaMode::Opaque => "OPAQUE",
        ImportedAlphaMode::Mask => "MASK",
        ImportedAlphaMode::Blend => "BLEND",
    };
    let mut m_fields = vec![
        format!("\"name\":{}", json_quote(&mat.name)),
        format!("\"pbrMetallicRoughness\":{{{}}}", pbr_fields.join(",")),
        format!(
            "\"emissiveFactor\":{}",
            fmt_json_f32_slice(&mat.emissive_factor.map(|c| c / emissive_strength))
        ),
        format!("\"alphaMode\":\"{alpha_str}\""),
        format!("\"doubleSided\":{}", mat.double_sided),
    ];
    if mat.alpha_mode == ImportedAlphaMode::Mask {
        m_fields.push(format!(
            "\"alphaCutoff\":{}",
            fmt_json_f32(mat.alpha_cutoff)
        ));
    }
    if let Some(idx) = mat.normal_texture {
        m_fields.push(format!(
            "\"normalTexture\":{{\"index\":{idx},\"scale\":{}}}",
            fmt_json_f32(mat.normal_scale)
        ));
    }
    if let Some(idx) = mat.occlusion_texture {
        m_fields.push(format!(
            "\"occlusionTexture\":{{\"index\":{idx},\"strength\":{}}}",
            fmt_json_f32(mat.occlusion_strength)
        ));
    }
    if let Some(idx) = mat.emissive_texture {
        m_fields.push(format!("\"emissiveTexture\":{{\"index\":{idx}}}"));
    }
    let ext_fields = crate::gltf_material::material_extension_fields(mat, emissive_strength);
    for name in ext_fields.iter().filter_map(|f| f.split('"').nth(1)) {
        if !extensions_used.iter().any(|used| used == name) {
            extensions_used.push(name.to_owned());
        }
    }
    if !ext_fields.is_empty() {
        m_fields.push(format!("\"extensions\":{{{}}}", ext_fields.join(",")));
    }
    format!("{{{}}}", m_fields.join(","))
}

pub(super) fn serialize_meshes(meshes: &[ImportedMesh], writer: &mut GlbBinWriter) -> Vec<String> {
    let mut meshes_json = Vec::with_capacity(meshes.len());
    for mesh in meshes {
        let mut prims_json = Vec::with_capacity(mesh.primitives.len());
        let mut target_names: Vec<String> = Vec::new();
        for prim in &mesh.primitives {
            prims_json.push(serialize_primitive(prim, &mut target_names, writer));
        }

        let mut mesh_fields = vec![
            format!("\"name\":{}", json_quote(&mesh.name)),
            format!("\"primitives\":[{}]", prims_json.join(",")),
        ];
        if !mesh.weights.is_empty() {
            mesh_fields.push(format!("\"weights\":{}", fmt_json_f32_slice(&mesh.weights)));
        }
        if !target_names.is_empty() {
            let quoted: Vec<String> = target_names.iter().map(|s| json_quote(s)).collect();
            mesh_fields.push(format!(
                "\"extras\":{{\"targetNames\":[{}]}}",
                quoted.join(",")
            ));
        }
        meshes_json.push(format!("{{{}}}", mesh_fields.join(",")));
    }
    meshes_json
}

fn serialize_primitive(
    prim: &ImportedPrimitive,
    target_names: &mut Vec<String>,
    writer: &mut GlbBinWriter,
) -> String {
    let v_count = prim.mesh.vertices.len();
    let pos_acc = writer.push_acc_f32_iter(
        v_count,
        "VEC3",
        true,
        Some(34962),
        prim.mesh.vertices.iter().map(|v| v.pos),
    );
    let norm_acc = writer.push_acc_f32_iter(
        v_count,
        "VEC3",
        false,
        Some(34962),
        prim.mesh.vertices.iter().map(|v| v.normal),
    );
    let uv_acc = writer.push_acc_f32_iter(
        v_count,
        "VEC2",
        false,
        Some(34962),
        prim.mesh.vertices.iter().map(|v| v.uv),
    );

    let mut attr_fields = vec![
        format!("\"POSITION\":{pos_acc}"),
        format!("\"NORMAL\":{norm_acc}"),
        format!("\"TEXCOORD_0\":{uv_acc}"),
    ];
    if prim.mesh.has_lightmap_uvs() {
        let uv1_f = prim.mesh.lightmap_uvs.as_flattened();
        let uv1_acc = writer.push_acc_f32(uv1_f, "VEC2", 2, false, Some(34962));
        attr_fields.push(format!("\"TEXCOORD_1\":{uv1_acc}"));
    }

    if !prim.skin_joints.is_empty() {
        let j_acc = writer.push_acc_with_bytes(
            prim.skin_joints.len() * 8,
            COMPONENT_U16,
            prim.skin_joints.len(),
            "VEC4",
            Some(34962),
            |bin| {
                for j in &prim.skin_joints {
                    for &c in j {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
            },
        );
        attr_fields.push(format!("\"JOINTS_0\":{j_acc}"));
    }

    if !prim.skin_weights.is_empty() {
        let w_acc = writer.push_acc_f32_iter(
            prim.skin_weights.len(),
            "VEC4",
            false,
            Some(34962),
            prim.skin_weights.iter().map(|&w| normalize_skin_weights(w)),
        );
        attr_fields.push(format!("\"WEIGHTS_0\":{w_acc}"));
    }

    // glTF reserves the largest value of an index type, so index 65 535 needs 32 bits.
    let wide = prim.mesh.indices.contains(&u16::MAX);
    let idx_acc = writer.push_acc_with_bytes(
        prim.mesh.indices.len() * if wide { 4 } else { 2 },
        if wide { COMPONENT_U32 } else { COMPONENT_U16 },
        prim.mesh.indices.len(),
        "SCALAR",
        Some(34963),
        |bin| {
            if wide {
                for &idx in &prim.mesh.indices {
                    bin.extend_from_slice(&u32::from(idx).to_le_bytes());
                }
            } else {
                for &idx in &prim.mesh.indices {
                    bin.extend_from_slice(&idx.to_le_bytes());
                }
            }
        },
    );

    let mut p_fields = vec![
        format!("\"attributes\":{{{}}}", attr_fields.join(",")),
        format!("\"indices\":{idx_acc}"),
    ];
    if let Some(mat_idx) = prim.material {
        p_fields.push(format!("\"material\":{mat_idx}"));
    }
    if !prim.morph_targets.is_empty() {
        let targets_json = serialize_morph_targets(&prim.morph_targets, target_names, writer);
        p_fields.push(format!("\"targets\":[{}]", targets_json.join(",")));
    }
    format!("{{{}}}", p_fields.join(","))
}

fn serialize_morph_targets(
    morph_targets: &[ImportedMorphTarget],
    target_names: &mut Vec<String>,
    writer: &mut GlbBinWriter,
) -> Vec<String> {
    let mut targets_json = Vec::with_capacity(morph_targets.len());
    for (ti, mt) in morph_targets.iter().enumerate() {
        if target_names.len() <= ti {
            target_names.push(mt.name.clone());
        }
        let mp_acc = writer.push_acc_f32(
            mt.position_deltas.as_flattened(),
            "VEC3",
            3,
            true,
            Some(34962),
        );
        if mt.normal_deltas.is_empty() {
            targets_json.push(format!("{{\"POSITION\":{mp_acc}}}"));
        } else {
            let mn_acc = writer.push_acc_f32(
                mt.normal_deltas.as_flattened(),
                "VEC3",
                3,
                false,
                Some(34962),
            );
            targets_json.push(format!("{{\"POSITION\":{mp_acc},\"NORMAL\":{mn_acc}}}"));
        }
    }
    targets_json
}

pub(super) fn serialize_skins(skins: &[ImportedSkin], writer: &mut GlbBinWriter) -> Vec<String> {
    let mut skins_json = Vec::with_capacity(skins.len());
    for skin in skins {
        let ibm_acc = writer.push_acc_f32_iter(
            skin.joints.len(),
            "MAT4",
            false,
            None,
            (0..skin.joints.len()).map(|i| {
                skin.inverse_bind_matrices
                    .get(i)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
                    .to_cols_array()
            }),
        );
        let joints_str: Vec<String> = skin.joints.iter().map(usize::to_string).collect();
        let mut sk_fields = vec![
            format!("\"name\":{}", json_quote(&skin.name)),
            format!("\"inverseBindMatrices\":{ibm_acc}"),
            format!("\"joints\":[{}]", joints_str.join(",")),
        ];
        if let Some(skel) = skin.skeleton {
            sk_fields.push(format!("\"skeleton\":{skel}"));
        }
        skins_json.push(format!("{{{}}}", sk_fields.join(",")));
    }
    skins_json
}

pub(super) fn serialize_animations(
    animations: &[ImportedAnimation],
    writer: &mut GlbBinWriter,
) -> Vec<String> {
    let mut anims_json = Vec::with_capacity(animations.len());
    for anim in animations {
        let mut samps = Vec::with_capacity(anim.channels.len());
        let mut chans = Vec::with_capacity(anim.channels.len());
        for (ci, ch) in anim.channels.iter().enumerate() {
            let in_acc = writer.push_acc_f32(&ch.times, "SCALAR", 1, true, None);
            let (out_kind, out_comps, path) = match ch.property {
                ImportedChannelProperty::Translation => ("VEC3", 3, "translation"),
                ImportedChannelProperty::Rotation => ("VEC4", 4, "rotation"),
                ImportedChannelProperty::Scale => ("VEC3", 3, "scale"),
                ImportedChannelProperty::MorphWeights => ("SCALAR", 1, "weights"),
            };
            let out_acc = writer.push_acc_f32(&ch.values, out_kind, out_comps, false, None);
            let interp = match ch.interpolation {
                ImportedInterpolation::Step => "STEP",
                ImportedInterpolation::Linear => "LINEAR",
                ImportedInterpolation::CubicSpline => "CUBICSPLINE",
            };
            samps.push(format!(
                "{{\"input\":{in_acc},\"interpolation\":\"{interp}\",\"output\":{out_acc}}}"
            ));
            chans.push(format!(
                "{{\"sampler\":{ci},\"target\":{{\"node\":{},\"path\":\"{path}\"}}}}",
                ch.target_node
            ));
        }
        anims_json.push(format!(
            "{{\"name\":{},\"samplers\":[{}],\"channels\":[{}]}}",
            json_quote(&anim.name),
            samps.join(","),
            chans.join(","),
        ));
    }
    anims_json
}

pub(super) fn serialize_nodes(nodes: &[GlbNodeEntry]) -> Vec<String> {
    let mut nodes_json = Vec::with_capacity(nodes.len());
    for entry in nodes {
        let n = &entry.node;
        let mut fields = vec![format!("\"name\":{}", json_quote(&n.name))];
        if let Some(mat) = entry.raw_matrix {
            fields.push(format!(
                "\"matrix\":{}",
                fmt_json_f32_slice(&mat.to_cols_array())
            ));
        } else {
            let t = n.transform;
            fields.push(format!(
                "\"translation\":{}",
                fmt_json_f32_slice(&t.position.to_array())
            ));
            fields.push(format!(
                "\"rotation\":{}",
                fmt_json_f32_slice(&[t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
            ));
            fields.push(format!(
                "\"scale\":{}",
                fmt_json_f32_slice(&t.scale.to_array())
            ));
        }
        if let Some(m) = n.mesh {
            fields.push(format!("\"mesh\":{m}"));
        }
        if let Some(sk) = n.skin {
            fields.push(format!("\"skin\":{sk}"));
        }
        if !n.children.is_empty() {
            let ch: Vec<String> = n.children.iter().map(usize::to_string).collect();
            fields.push(format!("\"children\":[{}]", ch.join(",")));
        }
        if !n.weights.is_empty() {
            fields.push(format!("\"weights\":{}", fmt_json_f32_slice(&n.weights)));
        }
        nodes_json.push(format!("{{{}}}", fields.join(",")));
    }
    nodes_json
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper assembling top-level glTF JSON sections"
)]
pub(super) fn assemble_top_level_json(
    writer: &GlbBinWriter,
    embed_data_uri: bool,
    extensions_used: &[String],
    images_json: &[String],
    samplers_json: &[String],
    textures_json: &[String],
    materials_json: &[String],
    meshes_json: &[String],
    nodes_json: &[String],
    roots_str: &[String],
    skins_json: &[String],
    anims_json: &[String],
) -> String {
    let mut top = vec![String::from(
        "\"asset\":{\"version\":\"2.0\",\"generator\":\"relic-core\"}",
    )];
    if !extensions_used.is_empty() {
        let quoted: Vec<String> = extensions_used.iter().map(|e| json_quote(e)).collect();
        top.push(format!("\"extensionsUsed\":[{}]", quoted.join(",")));
    }
    if !writer.bin.is_empty() {
        if embed_data_uri {
            let b64 = encode_base64(&writer.bin);
            top.push(format!(
                "\"buffers\":[{{\"byteLength\":{},\"uri\":\"data:application/octet-stream;base64,{b64}\"}}]",
                writer.bin.len()
            ));
        } else {
            top.push(format!(
                "\"buffers\":[{{\"byteLength\":{}}}]",
                writer.bin.len()
            ));
        }
    }
    if !writer.views_json.is_empty() {
        top.push(format!("\"bufferViews\":[{}]", writer.views_json.join(",")));
    }
    if !writer.accs_json.is_empty() {
        top.push(format!("\"accessors\":[{}]", writer.accs_json.join(",")));
    }
    if !images_json.is_empty() {
        top.push(format!("\"images\":[{}]", images_json.join(",")));
        top.push(format!("\"samplers\":[{}]", samplers_json.join(",")));
        top.push(format!("\"textures\":[{}]", textures_json.join(",")));
    }
    if !materials_json.is_empty() {
        top.push(format!("\"materials\":[{}]", materials_json.join(",")));
    }
    if !meshes_json.is_empty() {
        top.push(format!("\"meshes\":[{}]", meshes_json.join(",")));
    }
    if !nodes_json.is_empty() {
        top.push(format!("\"nodes\":[{}]", nodes_json.join(",")));
        top.push(format!(
            "\"scenes\":[{{\"name\":\"default\",\"nodes\":[{}]}}]",
            roots_str.join(",")
        ));
        top.push(String::from("\"scene\":0"));
    }
    if !skins_json.is_empty() {
        top.push(format!("\"skins\":[{}]", skins_json.join(",")));
    }
    if !anims_json.is_empty() {
        top.push(format!("\"animations\":[{}]", anims_json.join(",")));
    }
    format!("{{{}}}", top.join(","))
}
