//! glTF 2.0 / GLB container and JSON root decoding.

use std::borrow::Cow;
use std::fs;
use std::path::Path;

use super::accessor::{
    AccessorDef, AccessorKind, BufferViewDef, buffer_view_slice, component_byte_size,
    infer_mime_from_uri, map_gltf_filter, map_gltf_wrap,
};
use super::gltf_decode_anim::{decode_animations, decode_skins};
use super::gltf_decode_mesh::decode_meshes;
use super::gltf_decode_scene::{decode_nodes, decode_scenes};
use super::image::{GltfLoadOptions, read_u32_le};
use super::json::{JsonValue, decode_data_uri, json_f32_array, parse_json};
use super::types::{
    GltfAsset, ImportedAlphaMode, ImportedImage, ImportedMaterial, ImportedTexture,
};
use super::{AssetError, GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GLB_VERSION_2};
use crate::gltf_image::decode_image_bytes;
use crate::texture::{TextureFilter, TextureWrap};

fn validate_gltf_header(root: &JsonValue) -> Result<(), AssetError> {
    if root.as_object().is_none() {
        return Err(AssetError::MalformedJson(String::from(
            "glTF root must be a JSON object",
        )));
    }
    let asset_obj = root.get("asset").ok_or_else(|| {
        AssetError::MalformedJson(String::from("missing required glTF 'asset' header"))
    })?;
    let version_str = asset_obj
        .get("version")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| AssetError::MalformedJson(String::from("missing 'asset.version' string")))?;
    let major_str = version_str.split('.').next().unwrap_or("");
    let major = major_str.parse::<u32>().map_err(|_| {
        AssetError::MalformedJson(format!("invalid 'asset.version': '{version_str}'"))
    })?;
    if major != 2 {
        return Err(AssetError::UnsupportedVersion(major));
    }
    Ok(())
}

fn decode_buffers<'a>(
    root: &JsonValue,
    glb_bin: Option<&'a [u8]>,
    resolver: &mut impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<Vec<Cow<'a, [u8]>>, AssetError> {
    let Some(bufs_val) = root.get("buffers") else {
        return Ok(Vec::new());
    };
    let bufs_arr = bufs_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'buffers' must be an array")))?;
    let mut buffers: Vec<Cow<'a, [u8]>> = Vec::with_capacity(bufs_arr.len());
    for (bi, b_obj) in bufs_arr.iter().enumerate() {
        let byte_length = b_obj
            .get("byteLength")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!("buffers[{bi}] missing 'byteLength'"))
            })?;
        let data: Cow<'a, [u8]> = if let Some(uri_val) = b_obj.get("uri") {
            let uri = uri_val.as_str().ok_or_else(|| {
                AssetError::MalformedJson(format!("buffers[{bi}].uri must be a string"))
            })?;
            if uri.len() >= 5 && uri[..5].eq_ignore_ascii_case("data:") {
                Cow::Owned(decode_data_uri(uri)?.1)
            } else {
                Cow::Owned(resolver(uri)?)
            }
        } else if bi == 0 {
            Cow::Borrowed(glb_bin.ok_or(AssetError::MissingBuffer(0))?)
        } else {
            return Err(AssetError::MissingBuffer(bi));
        };
        if data.len() < byte_length {
            return Err(AssetError::MissingBuffer(bi));
        }
        buffers.push(data);
    }
    Ok(buffers)
}

fn decode_buffer_views(
    root: &JsonValue,
    buffers: &[Cow<'_, [u8]>],
) -> Result<Vec<BufferViewDef>, AssetError> {
    let Some(views_val) = root.get("bufferViews") else {
        return Ok(Vec::new());
    };
    let views_arr = views_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'bufferViews' must be an array")))?;
    let mut views = Vec::with_capacity(views_arr.len());
    for (vi, v_obj) in views_arr.iter().enumerate() {
        let buffer = v_obj
            .get("buffer")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!("bufferViews[{vi}] missing 'buffer'"))
            })?;
        if buffer >= buffers.len() {
            return Err(AssetError::MissingBuffer(buffer));
        }
        let byte_offset = match v_obj.get("byteOffset") {
            Some(v) => v.as_usize().ok_or_else(|| {
                AssetError::MalformedJson(format!("bufferViews[{vi}].byteOffset invalid"))
            })?,
            None => 0,
        };
        let byte_length = v_obj
            .get("byteLength")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!("bufferViews[{vi}] missing 'byteLength'"))
            })?;
        let byte_stride = match v_obj.get("byteStride") {
            Some(v) => {
                let s = v.as_usize().ok_or_else(|| {
                    AssetError::MalformedJson(format!("bufferViews[{vi}].byteStride invalid"))
                })?;
                if !(4..=252).contains(&s) {
                    return Err(AssetError::InvalidAccessor(format!(
                        "bufferViews[{vi}].byteStride {s} out of [4, 252]"
                    )));
                }
                Some(s)
            }
            None => None,
        };
        let end = byte_offset.checked_add(byte_length).ok_or_else(|| {
            AssetError::InvalidAccessor(format!("bufferViews[{vi}] byte range overflow"))
        })?;
        if end > buffers[buffer].len() {
            return Err(AssetError::InvalidAccessor(format!(
                "bufferViews[{vi}] range {byte_offset}..{end} exceeds buffer {buffer}"
            )));
        }
        views.push(BufferViewDef {
            buffer,
            byte_offset,
            byte_length,
            byte_stride,
        });
    }
    Ok(views)
}

fn decode_accessors(root: &JsonValue) -> Result<Vec<AccessorDef>, AssetError> {
    let Some(accs_val) = root.get("accessors") else {
        return Ok(Vec::new());
    };
    let accs_arr = accs_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'accessors' must be an array")))?;
    let mut accessors = Vec::with_capacity(accs_arr.len());
    for (ai, a_obj) in accs_arr.iter().enumerate() {
        let buffer_view = match a_obj.get("bufferView") {
            Some(v) => Some(v.as_usize().ok_or_else(|| {
                AssetError::MalformedJson(format!("accessors[{ai}].bufferView invalid"))
            })?),
            None => None,
        };
        let byte_offset = match a_obj.get("byteOffset") {
            Some(v) => v.as_usize().ok_or_else(|| {
                AssetError::MalformedJson(format!("accessors[{ai}].byteOffset invalid"))
            })?,
            None => 0,
        };
        let component_type = a_obj
            .get("componentType")
            .and_then(JsonValue::as_u32)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!("accessors[{ai}] missing 'componentType'"))
            })?;
        let _ = component_byte_size(component_type)?;
        let normalized = a_obj
            .get("normalized")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let count = a_obj
            .get("count")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| AssetError::MalformedJson(format!("accessors[{ai}] missing 'count'")))?;
        let kind_str = a_obj
            .get("type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| AssetError::MalformedJson(format!("accessors[{ai}] missing 'type'")))?;
        let kind = AccessorKind::from_str(kind_str).ok_or_else(|| {
            AssetError::InvalidAccessor(format!(
                "accessors[{ai}] unknown accessor type '{kind_str}'"
            ))
        })?;
        accessors.push(AccessorDef {
            buffer_view,
            byte_offset,
            component_type,
            normalized,
            count,
            kind,
        });
    }
    Ok(accessors)
}

fn decode_images(
    root: &JsonValue,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    options: GltfLoadOptions,
    resolver: &mut impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<Vec<ImportedImage>, AssetError> {
    let Some(imgs_val) = root.get("images") else {
        return Ok(Vec::new());
    };
    let imgs_arr = imgs_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'images' must be an array")))?;
    let mut images = Vec::with_capacity(imgs_arr.len());
    let mut pixel_budget = options.max_image_pixels;
    for (ii, img_obj) in imgs_arr.iter().enumerate() {
        let name = img_obj
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let mut mime_type = img_obj
            .get("mimeType")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);

        let bytes = if let Some(bv_val) = img_obj.get("bufferView") {
            let bv = bv_val.as_usize().ok_or_else(|| {
                AssetError::MalformedJson(format!("images[{ii}].bufferView invalid"))
            })?;
            buffer_view_slice(buffers, views, bv)?.0.to_vec()
        } else if let Some(uri_val) = img_obj.get("uri") {
            let uri = uri_val.as_str().ok_or_else(|| {
                AssetError::MalformedJson(format!("images[{ii}].uri must be a string"))
            })?;
            if uri.len() >= 5 && uri[..5].eq_ignore_ascii_case("data:") {
                let (uri_mime, decoded) = decode_data_uri(uri)?;
                if mime_type.is_none() {
                    mime_type = uri_mime;
                }
                decoded
            } else {
                if mime_type.is_none() {
                    mime_type = infer_mime_from_uri(uri);
                }
                resolver(uri)?
            }
        } else {
            Vec::new()
        };

        let texture = decode_image_bytes(&bytes, mime_type.as_deref(), options, &mut pixel_budget);
        images.push(ImportedImage {
            name,
            mime_type,
            bytes,
            texture,
        });
    }
    Ok(images)
}

fn decode_samplers(root: &JsonValue) -> Result<Vec<(TextureWrap, TextureFilter)>, AssetError> {
    let Some(samps_val) = root.get("samplers") else {
        return Ok(Vec::new());
    };
    let samps_arr = samps_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'samplers' must be an array")))?;
    let mut samplers = Vec::with_capacity(samps_arr.len());
    for s_obj in samps_arr {
        let wrap = s_obj
            .get("wrapS")
            .or_else(|| s_obj.get("wrapT"))
            .and_then(JsonValue::as_u32)
            .map_or(TextureWrap::Repeat, map_gltf_wrap);
        let mag = s_obj.get("magFilter").and_then(JsonValue::as_u32);
        let min = s_obj.get("minFilter").and_then(JsonValue::as_u32);
        samplers.push((wrap, map_gltf_filter(mag, min)));
    }
    Ok(samplers)
}

fn decode_textures(
    root: &JsonValue,
    samplers: &[(TextureWrap, TextureFilter)],
    images: &mut [ImportedImage],
) -> Result<Vec<ImportedTexture>, AssetError> {
    let Some(texs_val) = root.get("textures") else {
        return Ok(Vec::new());
    };
    let texs_arr = texs_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'textures' must be an array")))?;
    let mut textures = Vec::with_capacity(texs_arr.len());
    for t_obj in texs_arr {
        let name = t_obj
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let image = t_obj.get("source").and_then(JsonValue::as_usize);
        let (wrap, filter) = t_obj
            .get("sampler")
            .and_then(JsonValue::as_usize)
            .and_then(|si| samplers.get(si).copied())
            .unwrap_or((TextureWrap::Repeat, TextureFilter::Linear));

        let texture = image
            .and_then(|ii| images.get(ii))
            .and_then(|img| img.texture.clone())
            .map(|tex| tex.with_wrap(wrap).with_filter(filter));

        if let Some(ii) = image
            && let Some(img_slot) = images.get_mut(ii)
            && let Some(existing) = img_slot.texture.take()
        {
            img_slot.texture = Some(existing.with_wrap(wrap).with_filter(filter));
        }

        textures.push(ImportedTexture {
            name,
            image,
            wrap,
            filter,
            texture,
        });
    }
    Ok(textures)
}

fn decode_materials(root: &JsonValue) -> Result<Vec<ImportedMaterial>, AssetError> {
    let Some(mats_val) = root.get("materials") else {
        return Ok(Vec::new());
    };
    let mats_arr = mats_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'materials' must be an array")))?;
    let mut materials = Vec::with_capacity(mats_arr.len());
    for (mi, m_obj) in mats_arr.iter().enumerate() {
        materials.push(decode_material(mi, m_obj)?);
    }
    Ok(materials)
}

fn decode_material(mi: usize, m_obj: &JsonValue) -> Result<ImportedMaterial, AssetError> {
    let mut mat =
        ImportedMaterial::new(m_obj.get("name").and_then(JsonValue::as_str).unwrap_or(""));
    if let Some(pbr) = m_obj.get("pbrMetallicRoughness") {
        if let Some(bcf) = pbr.get("baseColorFactor") {
            mat.base_color_factor =
                json_f32_array::<4>(bcf, &format!("materials[{mi}].baseColorFactor"))?;
        }
        if let Some(mf) = pbr.get("metallicFactor").and_then(JsonValue::as_f32) {
            mat.metallic_factor = mf;
        }
        if let Some(rf) = pbr.get("roughnessFactor").and_then(JsonValue::as_f32) {
            mat.roughness_factor = rf;
        }
        if let Some(bct) = pbr.get("baseColorTexture") {
            mat.base_color_texture = bct.get("index").and_then(JsonValue::as_usize);
        }
        if let Some(mrt) = pbr.get("metallicRoughnessTexture") {
            mat.metallic_roughness_texture = mrt.get("index").and_then(JsonValue::as_usize);
        }
    }
    if let Some(nt) = m_obj.get("normalTexture") {
        mat.normal_texture = nt.get("index").and_then(JsonValue::as_usize);
        if let Some(scale) = nt.get("scale").and_then(JsonValue::as_f32) {
            mat.normal_scale = scale;
        }
    }
    if let Some(ot) = m_obj.get("occlusionTexture") {
        mat.occlusion_texture = ot.get("index").and_then(JsonValue::as_usize);
        if let Some(strength) = ot.get("strength").and_then(JsonValue::as_f32) {
            mat.occlusion_strength = strength.clamp(0.0, 1.0);
        }
    }
    if let Some(ef) = m_obj.get("emissiveFactor") {
        mat.emissive_factor = json_f32_array::<3>(ef, &format!("materials[{mi}].emissiveFactor"))?;
    }
    if let Some(et) = m_obj.get("emissiveTexture") {
        mat.emissive_texture = et.get("index").and_then(JsonValue::as_usize);
    }
    if let Some(mode_str) = m_obj.get("alphaMode").and_then(JsonValue::as_str) {
        mat.alpha_mode = match mode_str {
            "OPAQUE" => ImportedAlphaMode::Opaque,
            "MASK" => ImportedAlphaMode::Mask,
            "BLEND" => ImportedAlphaMode::Blend,
            other => {
                return Err(AssetError::MalformedJson(format!(
                    "materials[{mi}] unknown alphaMode '{other}'"
                )));
            }
        };
    }
    if let Some(cutoff) = m_obj.get("alphaCutoff").and_then(JsonValue::as_f32) {
        mat.alpha_cutoff = cutoff;
    }
    if let Some(ds) = m_obj.get("doubleSided").and_then(JsonValue::as_bool) {
        mat.double_sided = ds;
    }
    if let Some(exts) = m_obj.get("extensions") {
        crate::gltf_material::parse_material_extensions(exts, mi, &mut mat)?;
    }
    Ok(mat)
}

/// Marks textures referenced solely as linear data maps (normal / metallicRoughness / occlusion)
/// with `srgb = false`.
fn mark_linear_textures(materials: &[ImportedMaterial], textures: &mut [ImportedTexture]) {
    let mut used_srgb = vec![false; textures.len()];
    let mut used_linear = vec![false; textures.len()];
    for m in materials {
        for idx in [m.base_color_texture, m.emissive_texture]
            .into_iter()
            .flatten()
        {
            if let Some(slot) = used_srgb.get_mut(idx) {
                *slot = true;
            }
        }
        for idx in [
            m.normal_texture,
            m.metallic_roughness_texture,
            m.occlusion_texture,
        ]
        .into_iter()
        .flatten()
        {
            if let Some(slot) = used_linear.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for (ti, tex_entry) in textures.iter_mut().enumerate() {
        if used_linear[ti]
            && !used_srgb[ti]
            && let Some(t) = tex_entry.texture.take()
        {
            tex_entry.texture = Some(t.with_srgb(false));
        }
    }
}

fn decode_gltf_root(
    root: &JsonValue,
    glb_bin: Option<&[u8]>,
    options: GltfLoadOptions,
    mut resolver: impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<GltfAsset, AssetError> {
    validate_gltf_header(root)?;

    let buffers = decode_buffers(root, glb_bin, &mut resolver)?;
    let views = decode_buffer_views(root, &buffers)?;
    let accessors = decode_accessors(root)?;
    let mut images = decode_images(root, &buffers, &views, options, &mut resolver)?;
    let samplers = decode_samplers(root)?;
    let mut textures = decode_textures(root, &samplers, &mut images)?;
    let materials = decode_materials(root)?;
    mark_linear_textures(&materials, &mut textures);
    let meshes = decode_meshes(root, &buffers, &views, &accessors)?;
    let nodes = decode_nodes(root)?;
    let (scenes, default_scene) = decode_scenes(root, nodes.len())?;
    let skins = decode_skins(root, nodes.len(), &buffers, &views, &accessors)?;
    let animations = decode_animations(root, nodes.len(), &buffers, &views, &accessors)?;

    Ok(GltfAsset {
        images,
        textures,
        materials,
        meshes,
        nodes,
        scenes,
        default_scene,
        skins,
        animations,
    })
}

/// Parses a self-contained `.gltf` JSON document (using inline `data:` base64 URIs).
pub fn parse_gltf(json: &str) -> Result<GltfAsset, AssetError> {
    parse_gltf_with_options(json, GltfLoadOptions::default(), |uri| {
        Err(AssetError::Io(format!(
            "external URI '{uri}' requires parse_gltf_with_resolver or load_gltf_from_path"
        )))
    })
}

/// Parses a `.gltf` JSON document, resolving external `.bin` or image URIs through `resolver`.
pub fn parse_gltf_with_resolver(
    json: &str,
    resolver: impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<GltfAsset, AssetError> {
    parse_gltf_with_options(json, GltfLoadOptions::default(), resolver)
}

/// Parses a `.gltf` JSON document with custom [`GltfLoadOptions`] and an external URI `resolver`.
pub fn parse_gltf_with_options(
    json: &str,
    options: GltfLoadOptions,
    resolver: impl FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<GltfAsset, AssetError> {
    let root = parse_json(json)?;
    decode_gltf_root(&root, None, options, resolver)
}

/// Parses a binary `.glb` v2 byte buffer into a [`GltfAsset`].
pub fn parse_glb(bytes: &[u8]) -> Result<GltfAsset, AssetError> {
    parse_glb_with_options(bytes, GltfLoadOptions::default())
}

/// Parses a binary `.glb` v2 byte buffer with custom [`GltfLoadOptions`].
pub fn parse_glb_with_options(
    bytes: &[u8],
    options: GltfLoadOptions,
) -> Result<GltfAsset, AssetError> {
    let (json_str, bin_chunk) = extract_glb_chunks(bytes)?;
    let root = parse_json(json_str)?;
    decode_gltf_root(&root, bin_chunk, options, |uri| {
        Err(AssetError::Io(format!(
            "external URI '{uri}' unsupported in standalone parse_glb"
        )))
    })
}

fn extract_glb_chunks(bytes: &[u8]) -> Result<(&str, Option<&[u8]>), AssetError> {
    if bytes.len() < 12 {
        return Err(AssetError::InvalidMagic);
    }
    let magic = read_u32_le(bytes, 0).ok_or(AssetError::InvalidMagic)?;
    if magic != GLB_MAGIC {
        return Err(AssetError::InvalidMagic);
    }
    let version = read_u32_le(bytes, 4).ok_or(AssetError::InvalidMagic)?;
    if version != GLB_VERSION_2 {
        return Err(AssetError::UnsupportedVersion(version));
    }
    let total_len = read_u32_le(bytes, 8).ok_or(AssetError::InvalidMagic)? as usize;
    if total_len < 20 || total_len > bytes.len() {
        return Err(AssetError::MalformedJson(format!(
            "GLB header length {total_len} invalid for {} input bytes",
            bytes.len()
        )));
    }
    let container = &bytes[..total_len];

    let (json_bytes, mut offset) = read_glb_json_chunk(container)?;
    let json_str = std::str::from_utf8(json_bytes).map_err(|e| {
        AssetError::MalformedJson(format!("GLB JSON chunk is not valid UTF-8: {e}"))
    })?;

    let mut bin_chunk: Option<&[u8]> = None;
    while offset < container.len() {
        if offset + 8 > container.len() {
            return Err(AssetError::MalformedJson(String::from(
                "truncated GLB chunk header",
            )));
        }
        let chunk_len = read_u32_le(container, offset).unwrap_or(0) as usize;
        let chunk_type = read_u32_le(container, offset + 4).unwrap_or(0);
        offset += 8;
        let chunk_end = offset
            .checked_add(chunk_len)
            .ok_or_else(|| AssetError::MalformedJson(String::from("GLB chunk length overflow")))?;
        let payload = container.get(offset..chunk_end).ok_or_else(|| {
            AssetError::MalformedJson(String::from("truncated GLB chunk payload"))
        })?;
        if chunk_type == GLB_CHUNK_BIN && bin_chunk.is_none() {
            bin_chunk = Some(payload);
        }
        offset = chunk_end;
    }

    Ok((json_str, bin_chunk))
}

fn read_glb_json_chunk(container: &[u8]) -> Result<(&[u8], usize), AssetError> {
    let offset = 12usize;
    let first_chunk_len = read_u32_le(container, offset)
        .ok_or_else(|| AssetError::MalformedJson(String::from("missing GLB JSON chunk header")))?
        as usize;
    let first_chunk_type = read_u32_le(container, offset + 4)
        .ok_or_else(|| AssetError::MalformedJson(String::from("missing GLB JSON chunk type")))?;
    if first_chunk_type != GLB_CHUNK_JSON {
        return Err(AssetError::MalformedJson(String::from(
            "first GLB chunk must be JSON (0x4E4F534A)",
        )));
    }
    let payload_start = offset + 8;
    let json_end = payload_start
        .checked_add(first_chunk_len)
        .ok_or_else(|| AssetError::MalformedJson(String::from("GLB JSON chunk length overflow")))?;
    let json_bytes = container.get(payload_start..json_end).ok_or_else(|| {
        AssetError::MalformedJson(String::from("truncated GLB JSON chunk payload"))
    })?;
    Ok((json_bytes, json_end))
}

/// Loads a `.gltf` (or `.glb`) file from `path`, resolving relative `.bin` and image files from
/// `path`'s parent directory.
pub fn load_gltf_from_path(path: impl AsRef<Path>) -> Result<GltfAsset, AssetError> {
    load_gltf_from_path_with_options(path, GltfLoadOptions::default())
}

/// Loads a `.gltf` (or `.glb`) file from `path` with custom [`GltfLoadOptions`].
pub fn load_gltf_from_path_with_options(
    path: impl AsRef<Path>,
    options: GltfLoadOptions,
) -> Result<GltfAsset, AssetError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| AssetError::Io(format!("{}: {e}", path.display())))?;
    if bytes.len() >= 4 && read_u32_le(&bytes, 0) == Some(GLB_MAGIC) {
        return parse_glb_with_options(&bytes, options);
    }
    let json_str = std::str::from_utf8(&bytes).map_err(|e| {
        AssetError::MalformedJson(format!("{}: invalid UTF-8: {e}", path.display()))
    })?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    parse_gltf_with_options(json_str, options, |rel_uri| {
        let resolved = base_dir.join(rel_uri);
        fs::read(&resolved).map_err(|e| AssetError::Io(format!("{}: {e}", resolved.display())))
    })
}

/// Loads a binary `.glb` v2 file from `path`.
pub fn load_glb_from_path(path: impl AsRef<Path>) -> Result<GltfAsset, AssetError> {
    load_glb_from_path_with_options(path, GltfLoadOptions::default())
}

/// Loads a binary `.glb` v2 file from `path` with custom [`GltfLoadOptions`].
pub fn load_glb_from_path_with_options(
    path: impl AsRef<Path>,
    options: GltfLoadOptions,
) -> Result<GltfAsset, AssetError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| AssetError::Io(format!("{}: {e}", path.display())))?;
    parse_glb_with_options(&bytes, options)
}
