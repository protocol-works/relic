//! glTF 2.0 skin and animation decoders.

use std::borrow::Cow;

use glam::Mat4;

use super::AssetError;
use super::accessor::{
    AccessorDef, AccessorKind, BufferViewDef, read_accessor_floats, read_accessor_mat4,
};
use super::json::JsonValue;
use super::types::{
    ImportedAnimation, ImportedAnimationChannel, ImportedChannelProperty, ImportedInterpolation,
    ImportedSkin,
};

pub(super) fn decode_skins(
    root: &JsonValue,
    node_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<ImportedSkin>, AssetError> {
    let Some(skins_val) = root.get("skins") else {
        return Ok(Vec::new());
    };
    let skins_arr = skins_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'skins' must be an array")))?;
    let mut skins = Vec::with_capacity(skins_arr.len());
    for (si, sk_obj) in skins_arr.iter().enumerate() {
        let name = sk_obj
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let skeleton = sk_obj.get("skeleton").and_then(JsonValue::as_usize);
        let joints_arr = sk_obj
            .get("joints")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!("skins[{si}] missing 'joints' array"))
            })?;
        let mut joints = Vec::with_capacity(joints_arr.len());
        for j_val in joints_arr {
            let j_idx = j_val.as_usize().ok_or_else(|| {
                AssetError::MalformedJson(format!("skins[{si}].joints invalid index"))
            })?;
            if j_idx >= node_count {
                return Err(AssetError::MalformedJson(format!(
                    "skins[{si}] joint {j_idx} out of bounds"
                )));
            }
            joints.push(j_idx);
        }
        let mut inverse_bind_matrices = match sk_obj
            .get("inverseBindMatrices")
            .and_then(JsonValue::as_usize)
        {
            Some(ibm_acc) => read_accessor_mat4(buffers, views, accessors, ibm_acc)?,
            None => Vec::new(),
        };
        inverse_bind_matrices.resize(joints.len(), Mat4::IDENTITY);
        skins.push(ImportedSkin {
            name,
            skeleton,
            joints,
            inverse_bind_matrices,
        });
    }
    Ok(skins)
}

struct AnimSamplerDef {
    input: usize,
    output: usize,
    interpolation: ImportedInterpolation,
}

pub(super) fn decode_animations(
    root: &JsonValue,
    node_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Vec<ImportedAnimation>, AssetError> {
    let Some(anims_val) = root.get("animations") else {
        return Ok(Vec::new());
    };
    let anims_arr = anims_val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(String::from("'animations' must be an array")))?;
    let mut animations = Vec::with_capacity(anims_arr.len());
    for (ai, anim_obj) in anims_arr.iter().enumerate() {
        animations.push(decode_animation(
            ai, anim_obj, node_count, buffers, views, accessors,
        )?);
    }
    Ok(animations)
}

fn decode_animation(
    ai: usize,
    anim_obj: &JsonValue,
    node_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<ImportedAnimation, AssetError> {
    let name = anim_obj
        .get("name")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let samplers_arr = anim_obj
        .get("samplers")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| AssetError::MalformedJson(format!("animations[{ai}] missing 'samplers'")))?;
    let channels_arr = anim_obj
        .get("channels")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| AssetError::MalformedJson(format!("animations[{ai}] missing 'channels'")))?;

    let anim_samplers = decode_anim_samplers(ai, samplers_arr)?;
    let mut channels = Vec::with_capacity(channels_arr.len());
    for (chi, ch_obj) in channels_arr.iter().enumerate() {
        if let Some(ch) = decode_anim_channel(
            ai,
            chi,
            ch_obj,
            &anim_samplers,
            node_count,
            buffers,
            views,
            accessors,
        )? {
            channels.push(ch);
        }
    }
    Ok(ImportedAnimation { name, channels })
}

fn decode_anim_samplers(
    ai: usize,
    samplers_arr: &[JsonValue],
) -> Result<Vec<AnimSamplerDef>, AssetError> {
    let mut anim_samplers = Vec::with_capacity(samplers_arr.len());
    for (smi, sm_obj) in samplers_arr.iter().enumerate() {
        let input = sm_obj
            .get("input")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!(
                    "animations[{ai}].samplers[{smi}] missing 'input'"
                ))
            })?;
        let output = sm_obj
            .get("output")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                AssetError::MalformedJson(format!(
                    "animations[{ai}].samplers[{smi}] missing 'output'"
                ))
            })?;
        let interpolation = match sm_obj
            .get("interpolation")
            .and_then(JsonValue::as_str)
            .unwrap_or("LINEAR")
        {
            "STEP" => ImportedInterpolation::Step,
            "LINEAR" => ImportedInterpolation::Linear,
            "CUBICSPLINE" => ImportedInterpolation::CubicSpline,
            other => {
                return Err(AssetError::MalformedJson(format!(
                    "animations[{ai}].samplers[{smi}] unknown interpolation '{other}'"
                )));
            }
        };
        anim_samplers.push(AnimSamplerDef {
            input,
            output,
            interpolation,
        });
    }
    Ok(anim_samplers)
}

fn decode_anim_channel(
    ai: usize,
    chi: usize,
    ch_obj: &JsonValue,
    anim_samplers: &[AnimSamplerDef],
    node_count: usize,
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
) -> Result<Option<ImportedAnimationChannel>, AssetError> {
    let sampler_idx = ch_obj
        .get("sampler")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| {
            AssetError::MalformedJson(format!(
                "animations[{ai}].channels[{chi}] missing 'sampler'"
            ))
        })?;
    let sampler = anim_samplers.get(sampler_idx).ok_or_else(|| {
        AssetError::MalformedJson(format!(
            "animations[{ai}].channels[{chi}] sampler {sampler_idx} out of bounds"
        ))
    })?;
    let target_obj = ch_obj.get("target").ok_or_else(|| {
        AssetError::MalformedJson(format!("animations[{ai}].channels[{chi}] missing 'target'"))
    })?;
    let Some(target_node) = target_obj.get("node").and_then(JsonValue::as_usize) else {
        // Per glTF 2.0 spec, channels without `target.node` are ignored.
        return Ok(None);
    };
    if target_node >= node_count {
        return Err(AssetError::MalformedJson(format!(
            "animations[{ai}].channels[{chi}] target node {target_node} out of bounds"
        )));
    }
    let path_str = target_obj
        .get("path")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            AssetError::MalformedJson(format!(
                "animations[{ai}].channels[{chi}] missing 'target.path'"
            ))
        })?;
    let property = match path_str {
        "translation" => ImportedChannelProperty::Translation,
        "rotation" => ImportedChannelProperty::Rotation,
        "scale" => ImportedChannelProperty::Scale,
        "weights" => ImportedChannelProperty::MorphWeights,
        _ => return Ok(None),
    };

    let (_, times) = read_accessor_floats(
        buffers,
        views,
        accessors,
        sampler.input,
        Some(AccessorKind::Scalar),
    )?;
    let expected_out = match property {
        ImportedChannelProperty::Translation | ImportedChannelProperty::Scale => {
            Some(AccessorKind::Vec3)
        }
        ImportedChannelProperty::Rotation => Some(AccessorKind::Vec4),
        ImportedChannelProperty::MorphWeights => Some(AccessorKind::Scalar),
    };
    let (_, values) =
        read_accessor_floats(buffers, views, accessors, sampler.output, expected_out)?;
    Ok(Some(ImportedAnimationChannel {
        target_node,
        property,
        interpolation: sampler.interpolation,
        times,
        values,
    }))
}
