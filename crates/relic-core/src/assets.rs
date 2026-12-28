//! Zero-dependency 3D asset loaders and writers for Wavefront `.obj` / `.mtl` and glTF 2.0
//! (`.gltf` JSON + `.glb` binary containers), including hierarchy, PBR materials, textures,
//! morph targets, skeletal skinning attributes, keyframe animation channels, and [`GlbBuilder`].

mod accessor;
mod glb_export;
mod glb_writer;
mod gltf_decode;
mod gltf_decode_anim;
mod gltf_decode_mesh;
mod gltf_decode_scene;
mod image;
mod instantiate;
mod json;
mod obj;
mod types;

#[cfg(test)]
mod tests;

use std::fmt;

pub use glb_export::GlbBuilder;
pub use gltf_decode::{
    load_glb_from_path, load_glb_from_path_with_options, load_gltf_from_path,
    load_gltf_from_path_with_options, parse_glb, parse_glb_with_options, parse_gltf,
    parse_gltf_with_options, parse_gltf_with_resolver,
};
pub use image::{GltfLoadOptions, ImageDecoder};
pub use obj::{
    ObjAsset, ObjObject, ObjSubmesh, load_obj_from_path, parse_mtl, parse_obj, parse_obj_with_mtl,
    write_obj,
};
pub use types::{
    GltfAnimatedInstance, GltfAsset, GltfSceneInstance, ImportedAlphaMode, ImportedAnimation,
    ImportedAnimationChannel, ImportedChannelProperty, ImportedImage, ImportedInterpolation,
    ImportedMaterial, ImportedMesh, ImportedMorphTarget, ImportedNode, ImportedPrimitive,
    ImportedScene, ImportedSkin, ImportedTexture,
};

pub(crate) use image::{decode_raw_rgba8, decode_uncompressed_bmp, decode_uncompressed_tga};
pub(crate) use json::{JsonValue, fmt_json_f32, fmt_json_f32_slice, json_f32_array};

/// Maximum vertex count per [`crate::MeshData`] submesh chunk (`u16::MAX = 65535`).
pub const MAX_SUBMESH_VERTICES: usize = u16::MAX as usize;

const GLB_MAGIC: u32 = 0x4654_6C67;
const GLB_VERSION_2: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
const GLB_CHUNK_BIN: u32 = 0x004E_4942;

const COMPONENT_I8: u32 = 5120;
const COMPONENT_U8: u32 = 5121;
const COMPONENT_I16: u32 = 5122;
const COMPONENT_U16: u32 = 5123;
const COMPONENT_U32: u32 = 5125;
const COMPONENT_F32: u32 = 5126;

const MAX_JSON_DEPTH: usize = 128;

/// Error returned when parsing, resolving, or decoding a 3D asset fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetError {
    /// Filesystem I/O or external URI resolution error.
    Io(String),
    /// Binary container does not start with the expected magic signature (`glTF` `0x46546C67`).
    InvalidMagic,
    /// Binary or JSON container targets an unsupported specification version.
    UnsupportedVersion(u32),
    /// Malformed or schema-invalid JSON document.
    MalformedJson(String),
    /// Malformed Wavefront `.obj` or `.mtl` directive or out-of-range face index.
    MalformedObj(String),
    /// Malformed or truncated Radiance `.hdr` (`RGBE`) environment map.
    MalformedHdr(String),
    /// Referenced glTF buffer index is missing, unresolved, or truncated.
    MissingBuffer(usize),
    /// Referenced glTF `bufferView` or `accessor` is out of bounds or uses an invalid layout.
    InvalidAccessor(String),
    /// Malformed RFC-4648 base64 string or `data:` URI.
    Base64(String),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "asset I/O error: {msg}"),
            Self::InvalidMagic => write!(f, "invalid binary glTF magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported asset version: {v}"),
            Self::MalformedJson(msg) => write!(f, "malformed glTF JSON: {msg}"),
            Self::MalformedObj(msg) => write!(f, "malformed Wavefront OBJ/MTL: {msg}"),
            Self::MalformedHdr(msg) => write!(f, "malformed Radiance HDR: {msg}"),
            Self::MissingBuffer(idx) => write!(f, "missing or truncated glTF buffer {idx}"),
            Self::InvalidAccessor(msg) => write!(f, "invalid glTF accessor/bufferView: {msg}"),
            Self::Base64(msg) => write!(f, "invalid base64 data: {msg}"),
        }
    }
}

impl std::error::Error for AssetError {}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}
