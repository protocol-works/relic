//! [`Texture2D`] (RGBA8 + mip chains + BC1–BC7 / ASTC compressed payloads) and
//! [`StandardMaterial`] binary section codecs.

use super::wire::{ByteReader, ByteWriter};
use super::{BundleEntryKind, BundleError};
use crate::material::{
    BlendMode, DetailMap, EyeParams, MarschnerHairParams, Parallax, StandardMaterial,
    SurfaceWeathering,
};
use crate::texture::{
    CompressedFormat, CompressedTexture, CookedTextureParts, MAX_ANISOTROPY, Texture2D,
    TextureFilter, TextureId, TextureWrap, full_mip_level_count, mip_extent,
};

const TEX_FLAG_SRGB: u8 = 1 << 0;
const TEX_FLAG_GEN_MIPS: u8 = 1 << 1;
const TEX_FLAG_CPU_MIPS: u8 = 1 << 2;
const TEX_FLAG_HAS_COMPRESSED: u8 = 1 << 3;

const MAT_BOOL_DEPTH_WRITE: u8 = 1 << 0;
const MAT_BOOL_DOUBLE_SIDED: u8 = 1 << 1;
const MAT_BOOL_WIREFRAME: u8 = 1 << 2;
const MAT_BOOL_ALPHA_TO_COVERAGE: u8 = 1 << 3;
const MAT_BOOL_SHADOW_CATCHER: u8 = 1 << 4;
const MAT_BOOL_HEX_TILING: u8 = 1 << 5;

const MAT_EXT_DETAIL_MAP: u8 = 1 << 0;
const MAT_EXT_PARALLAX: u8 = 1 << 1;
const MAT_EXT_WEATHERING: u8 = 1 << 2;
const MAT_EXT_STRAND: u8 = 1 << 3;
const MAT_EXT_MARSCHNER_HAIR: u8 = 1 << 4;
const MAT_EXT_EYE: u8 = 1 << 5;

/// Maximum single-texture RGBA8 base pixel count accepted from a `.relicpack` buffer (`2^26`,
/// matching [`crate::MAX_PNG_PIXELS`], i.e. `8192 × 8192` = `256` MiB).
const MAX_BUNDLE_TEXTURE_PIXELS: usize = 1 << 26;

/// Lightweight texture header summary used by CLI `--inspect` without copying pixel buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSectionInfo {
    /// Base width in texels.
    pub width: u32,
    /// Base height in texels.
    pub height: u32,
    /// Total stored RGBA8 levels (`1` + extra precomputed mips).
    pub rgba_mip_levels: u32,
    /// Optional GPU block-compressed format and stored level count.
    pub compressed: Option<(CompressedFormat, u32)>,
    /// Whether RGB channels use sRGB transfer encoding.
    pub srgb: bool,
    /// UV wrapping mode.
    pub wrap: TextureWrap,
    /// Sampling filter mode.
    pub filter: TextureFilter,
    /// Maximum anisotropic ratio (`1..=16`).
    pub anisotropy: u8,
}

fn encode_wrap(wrap: TextureWrap) -> u8 {
    match wrap {
        TextureWrap::Repeat => 0,
        TextureWrap::ClampToEdge => 1,
        TextureWrap::MirrorRepeat => 2,
    }
}

fn decode_wrap(r: &mut ByteReader<'_>) -> Result<TextureWrap, BundleError> {
    match r.read_u8()? {
        0 => Ok(TextureWrap::Repeat),
        1 => Ok(TextureWrap::ClampToEdge),
        2 => Ok(TextureWrap::MirrorRepeat),
        other => Err(r.corrupt(format!("unknown TextureWrap tag {other}"))),
    }
}

fn encode_filter(filter: TextureFilter) -> u8 {
    match filter {
        TextureFilter::Linear => 0,
        TextureFilter::Nearest => 1,
    }
}

fn decode_filter(r: &mut ByteReader<'_>) -> Result<TextureFilter, BundleError> {
    match r.read_u8()? {
        0 => Ok(TextureFilter::Linear),
        1 => Ok(TextureFilter::Nearest),
        other => Err(r.corrupt(format!("unknown TextureFilter tag {other}"))),
    }
}

fn encode_compressed_format(w: &mut ByteWriter, fmt: CompressedFormat) -> Result<(), BundleError> {
    if !fmt.is_valid() {
        return Err(BundleError::InvalidInput(
            "invalid ASTC block footprint on CompressedTexture".into(),
        ));
    }
    match fmt {
        CompressedFormat::Bc1 => {
            w.write_u8(1);
            w.write_u8(4);
            w.write_u8(4);
        }
        CompressedFormat::Bc3 => {
            w.write_u8(2);
            w.write_u8(4);
            w.write_u8(4);
        }
        CompressedFormat::Bc4 => {
            w.write_u8(3);
            w.write_u8(4);
            w.write_u8(4);
        }
        CompressedFormat::Bc5 => {
            w.write_u8(4);
            w.write_u8(4);
            w.write_u8(4);
        }
        CompressedFormat::Bc7 => {
            w.write_u8(5);
            w.write_u8(4);
            w.write_u8(4);
        }
        CompressedFormat::Astc {
            block_width,
            block_height,
        } => {
            w.write_u8(6);
            w.write_u8(block_width);
            w.write_u8(block_height);
        }
    }
    w.write_u8(0);
    Ok(())
}

fn decode_compressed_format(r: &mut ByteReader<'_>) -> Result<CompressedFormat, BundleError> {
    let tag = r.read_u8()?;
    let bw = r.read_u8()?;
    let bh = r.read_u8()?;
    let pad = r.read_u8()?;
    if pad != 0 {
        return Err(r.corrupt("non-zero compressed format padding byte"));
    }
    match tag {
        1 if (bw, bh) == (4, 4) => Ok(CompressedFormat::Bc1),
        2 if (bw, bh) == (4, 4) => Ok(CompressedFormat::Bc3),
        3 if (bw, bh) == (4, 4) => Ok(CompressedFormat::Bc4),
        4 if (bw, bh) == (4, 4) => Ok(CompressedFormat::Bc5),
        5 if (bw, bh) == (4, 4) => Ok(CompressedFormat::Bc7),
        6 => CompressedFormat::astc(bw, bh)
            .ok_or_else(|| r.corrupt(format!("invalid ASTC block footprint {bw}x{bh}"))),
        _ => Err(r.corrupt(format!(
            "unknown or mismatched CompressedFormat ({tag}, {bw}x{bh})"
        ))),
    }
}

pub(super) fn encode_texture(tex: &Texture2D) -> Result<Vec<u8>, BundleError> {
    if !tex.has_pixels() {
        return Err(BundleError::InvalidInput(
            "cannot serialize a Texture2D whose CPU pixels have been released".into(),
        ));
    }
    let width = tex.width();
    let height = tex.height();
    let mip_levels = tex.mip_level_count();
    let extra_mips = mip_levels.saturating_sub(1);

    let mut flags = 0_u8;
    if tex.srgb() {
        flags |= TEX_FLAG_SRGB;
    }
    if tex.generate_mipmaps() {
        flags |= TEX_FLAG_GEN_MIPS;
    }
    if tex.has_cpu_mipmaps() {
        flags |= TEX_FLAG_CPU_MIPS;
    }
    if tex.compressed().is_some() {
        flags |= TEX_FLAG_HAS_COMPRESSED;
    }

    let comp_bytes = tex.compressed().map_or(0, CompressedTexture::byte_len);
    let mut w = ByteWriter::with_capacity(32 + tex.rgba().len() * 4 / 3 + comp_bytes);
    w.write_u32(width);
    w.write_u32(height);
    w.write_u8(flags);
    w.write_u8(encode_wrap(tex.wrap()));
    w.write_u8(encode_filter(tex.filter()));
    w.write_u8(tex.anisotropy());
    w.write_u32(extra_mips);

    w.write_u32(tex.rgba().len() as u32);
    w.write_bytes(tex.rgba());

    for level in 1..mip_levels {
        let Some(mip_bytes) = tex.mip_level(level) else {
            return Err(BundleError::InvalidInput(format!(
                "missing Texture2D mip level {level}"
            )));
        };
        w.write_u32(mip_bytes.len() as u32);
        w.write_bytes(mip_bytes);
    }

    if let Some(comp) = tex.compressed() {
        encode_compressed_format(&mut w, comp.format())?;
        let c_levels = comp.level_count();
        w.write_u32(c_levels);
        for level in 0..c_levels {
            let Some(c_bytes) = comp.level(level) else {
                return Err(BundleError::InvalidInput(format!(
                    "missing CompressedTexture level {level}"
                )));
            };
            w.write_u32(c_bytes.len() as u32);
            w.write_bytes(c_bytes);
        }
    }

    Ok(w.into_inner())
}

pub(super) fn inspect_texture_header(bytes: &[u8]) -> Result<TextureSectionInfo, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Texture);
    let width = r.read_u32()?;
    let height = r.read_u32()?;
    if width == 0 || height == 0 {
        return Err(r.corrupt("zero texture dimensions"));
    }
    let flags = r.read_u8()?;
    let wrap = decode_wrap(&mut r)?;
    let filter = decode_filter(&mut r)?;
    let anisotropy = r.read_u8()?;
    let extra_mips = r.read_u32()?;

    let base_len = r.read_u32()? as usize;
    let _ = r.read_exact(base_len)?;
    for _ in 0..extra_mips {
        let mlen = r.read_u32()? as usize;
        let _ = r.read_exact(mlen)?;
    }

    let compressed = if flags & TEX_FLAG_HAS_COMPRESSED != 0 {
        let fmt = decode_compressed_format(&mut r)?;
        let levels = r.read_u32()?;
        Some((fmt, levels))
    } else {
        None
    };

    Ok(TextureSectionInfo {
        width,
        height,
        rgba_mip_levels: 1_u32.saturating_add(extra_mips),
        compressed,
        srgb: flags & TEX_FLAG_SRGB != 0,
        wrap,
        filter,
        anisotropy,
    })
}

pub(super) fn decode_texture(bytes: &[u8]) -> Result<Texture2D, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Texture);
    let width = r.read_u32()?;
    let height = r.read_u32()?;
    if width == 0 || height == 0 {
        return Err(r.corrupt("texture width and height must be >= 1"));
    }
    let Some(pixels) = (width as usize).checked_mul(height as usize) else {
        return Err(r.corrupt("texture dimensions overflow"));
    };
    if pixels > MAX_BUNDLE_TEXTURE_PIXELS {
        return Err(r.corrupt(format!(
            "texture pixel count {pixels} exceeds limit {MAX_BUNDLE_TEXTURE_PIXELS}"
        )));
    }

    let flags = r.read_u8()?;
    let known_mask =
        TEX_FLAG_SRGB | TEX_FLAG_GEN_MIPS | TEX_FLAG_CPU_MIPS | TEX_FLAG_HAS_COMPRESSED;
    if flags & !known_mask != 0 {
        return Err(r.corrupt(format!("unsupported texture flags {flags:#x}")));
    }
    let wrap = decode_wrap(&mut r)?;
    let filter = decode_filter(&mut r)?;
    let anisotropy = r.read_u8()?;
    if anisotropy == 0 || anisotropy > MAX_ANISOTROPY {
        return Err(r.corrupt(format!(
            "texture anisotropy {anisotropy} outside 1..={MAX_ANISOTROPY}"
        )));
    }

    let max_levels = full_mip_level_count(width, height);
    let extra_mips = r.read_u32()?;
    if extra_mips >= max_levels {
        return Err(r.corrupt(format!(
            "extra_mips {extra_mips} exceeds full chain ({max_levels} total levels)"
        )));
    }

    let expected_base = pixels * 4;
    let base_len = r.read_u32()? as usize;
    if base_len != expected_base {
        return Err(r.corrupt(format!(
            "base RGBA8 byte length {base_len} != expected {expected_base}"
        )));
    }
    let rgba = r.read_exact(base_len)?.to_vec();

    let mut mips = Vec::with_capacity(extra_mips as usize);
    for level in 1..=extra_mips {
        let (mw, mh) = mip_extent(width, height, level);
        let expected_mip = (mw as usize) * (mh as usize) * 4;
        let mlen = r.read_u32()? as usize;
        if mlen != expected_mip {
            return Err(r.corrupt(format!(
                "mip {level} byte length {mlen} != expected {expected_mip}"
            )));
        }
        mips.push(r.read_exact(mlen)?.to_vec());
    }

    let compressed = if flags & TEX_FLAG_HAS_COMPRESSED != 0 {
        let fmt = decode_compressed_format(&mut r)?;
        let c_levels = r.read_u32()?;
        if c_levels == 0 || c_levels > max_levels {
            return Err(r.corrupt(format!(
                "compressed level count {c_levels} outside 1..={max_levels}"
            )));
        }
        let mut comp_vec = Vec::with_capacity(c_levels as usize);
        for level in 0..c_levels {
            let (mw, mh) = mip_extent(width, height, level);
            let expected_c = fmt.level_byte_len(mw, mh);
            let clen = r.read_u32()? as usize;
            if clen != expected_c {
                return Err(r.corrupt(format!(
                    "compressed mip {level} byte length {clen} != expected {expected_c}"
                )));
            }
            comp_vec.push(r.read_exact(clen)?.to_vec());
        }
        let Some(ct) = CompressedTexture::try_new(fmt, width, height, comp_vec) else {
            return Err(r.corrupt("CompressedTexture validation failed"));
        };
        Some(ct)
    } else {
        None
    };

    r.finish()?;

    Texture2D::from_cooked_parts(CookedTextureParts {
        width,
        height,
        rgba,
        mips,
        compressed,
        mips_from_cpu_filter: flags & TEX_FLAG_CPU_MIPS != 0,
        generate_mipmaps: flags & TEX_FLAG_GEN_MIPS != 0,
        anisotropy,
        srgb: flags & TEX_FLAG_SRGB != 0,
        wrap,
        filter,
    })
    .ok_or_else(|| BundleError::CorruptPayload {
        kind: BundleEntryKind::Texture,
        detail: "Texture2D assembly validation failed".into(),
    })
}

fn encode_blend_mode(mode: BlendMode) -> u8 {
    match mode {
        BlendMode::Opaque => 0,
        BlendMode::Alpha => 1,
        BlendMode::Additive => 2,
    }
}

fn decode_blend_mode(r: &mut ByteReader<'_>) -> Result<BlendMode, BundleError> {
    match r.read_u8()? {
        0 => Ok(BlendMode::Opaque),
        1 => Ok(BlendMode::Alpha),
        2 => Ok(BlendMode::Additive),
        other => Err(r.corrupt(format!("unknown BlendMode tag {other}"))),
    }
}

#[inline]
fn write_tex_id(w: &mut ByteWriter, id: Option<TextureId>) {
    w.write_opt_u32(id.map(TextureId::raw));
}

#[inline]
fn read_tex_id(r: &mut ByteReader<'_>) -> Result<Option<TextureId>, BundleError> {
    Ok(r.read_opt_u32()?.map(TextureId::from_raw))
}

pub(super) fn encode_material(mat: &StandardMaterial) -> Vec<u8> {
    let mut w = ByteWriter::with_capacity(224);

    let mut bools = 0_u8;
    if mat.depth_write {
        bools |= MAT_BOOL_DEPTH_WRITE;
    }
    if mat.double_sided {
        bools |= MAT_BOOL_DOUBLE_SIDED;
    }
    if mat.wireframe {
        bools |= MAT_BOOL_WIREFRAME;
    }
    if mat.alpha_to_coverage {
        bools |= MAT_BOOL_ALPHA_TO_COVERAGE;
    }
    if mat.shadow_catcher {
        bools |= MAT_BOOL_SHADOW_CATCHER;
    }
    if mat.hex_tiling {
        bools |= MAT_BOOL_HEX_TILING;
    }

    let mut ext_mask = 0_u8;
    if mat.detail_map.is_some() {
        ext_mask |= MAT_EXT_DETAIL_MAP;
    }
    if mat.parallax.is_some() {
        ext_mask |= MAT_EXT_PARALLAX;
    }
    if mat.weathering.is_some() {
        ext_mask |= MAT_EXT_WEATHERING;
    }
    #[cfg(feature = "pbr-strand")]
    if mat.strand.is_some() {
        ext_mask |= MAT_EXT_STRAND;
    }
    if mat.marschner_hair.is_some() {
        ext_mask |= MAT_EXT_MARSCHNER_HAIR;
    }
    if mat.eye.is_some() {
        ext_mask |= MAT_EXT_EYE;
    }

    w.write_u8(encode_blend_mode(mat.blend_mode));
    w.write_u8(bools);
    w.write_u8(ext_mask);
    w.write_u8(0);

    w.write_f32_3(mat.color);
    w.write_f32(mat.metallic);
    w.write_f32(mat.roughness);
    w.write_f32(mat.emissive);
    w.write_f32(mat.rim);
    w.write_f32(mat.opacity);
    w.write_f32_2(mat.uv_scale);
    w.write_f32_2(mat.uv_offset);

    write_tex_id(&mut w, mat.albedo_map);
    write_tex_id(&mut w, mat.normal_map);
    write_tex_id(&mut w, mat.roughness_map);
    write_tex_id(&mut w, mat.emissive_map);
    write_tex_id(&mut w, mat.ao_map);

    w.write_f32(mat.normal_scale);
    w.write_f32(mat.clearcoat);
    w.write_f32(mat.clearcoat_roughness);
    w.write_f32(mat.transmission);
    w.write_f32(mat.ior);
    w.write_f32(mat.thickness);
    w.write_f32(mat.sheen);
    w.write_f32(mat.sheen_roughness);
    w.write_f32_3(mat.sheen_color);
    w.write_f32(mat.ao_intensity);
    w.write_f32(mat.alpha_cutoff);
    w.write_f32(mat.alpha_mip_scale);
    w.write_f32_3(mat.attenuation_color);
    w.write_f32(mat.attenuation_distance);
    w.write_f32(mat.anisotropy);
    w.write_f32(mat.anisotropy_rotation);
    w.write_f32(mat.iridescence);
    w.write_f32(mat.iridescence_ior);
    w.write_f32_2(mat.iridescence_thickness_range);
    w.write_f32(mat.translucency);
    w.write_f32_3(mat.translucency_color);
    w.write_f32(mat.wetness);
    w.write_f32(mat.glint_strength);
    w.write_f32(mat.glint_density);

    // Fixed cross-feature scalar slots keep bundles binary-compatible across feature flags.
    #[cfg(feature = "foliage-wind")]
    w.write_f32(mat.wind_sway);
    #[cfg(not(feature = "foliage-wind"))]
    w.write_f32(0.0);

    #[cfg(feature = "pbr-dispersion")]
    w.write_f32(mat.dispersion);
    #[cfg(not(feature = "pbr-dispersion"))]
    w.write_f32(0.0);

    if let Some(dm) = &mat.detail_map {
        w.write_u32(dm.texture.raw());
        w.write_f32_2(dm.uv_scale);
        w.write_f32_2(dm.uv_offset);
        w.write_f32(dm.albedo_strength);
        w.write_f32(dm.normal_strength);
        w.write_bool(dm.masked);
    }
    if let Some(px) = &mat.parallax {
        w.write_f32(px.scale);
        w.write_u32(px.min_steps);
        w.write_u32(px.max_steps);
        w.write_f32(px.fade_start);
        w.write_f32(px.fade_end);
    }
    if let Some(wt) = &mat.weathering {
        w.write_f32_3(wt.color);
        w.write_f32(wt.amount);
        w.write_f32(wt.roughness);
        w.write_f32(wt.slope_min);
        w.write_f32(wt.slope_sharpness);
        w.write_f32(wt.height_min);
        w.write_f32(wt.height_fade);
        w.write_f32(wt.noise_scale);
        w.write_f32(wt.noise_strength);
        w.write_f32(wt.cavity_bias);
    }
    #[cfg(feature = "pbr-strand")]
    if let Some(st) = &mat.strand {
        w.write_f32(st.primary_shift);
        w.write_f32(st.primary_gloss);
        w.write_f32(st.primary_strength);
        w.write_f32(st.secondary_shift);
        w.write_f32(st.secondary_gloss);
        w.write_f32_3(st.secondary_tint);
        w.write_f32(st.secondary_strength);
        w.write_f32(st.velvet_fuzz);
        w.write_f32(st.tangent_rotation);
    }
    if let Some(mh) = &mat.marschner_hair {
        w.write_f32(mh.melanin);
        w.write_f32(mh.melanin_redness);
        w.write_f32_3(mh.dye_color);
        w.write_f32(mh.roughness);
        w.write_f32(mh.azimuthal_roughness);
        w.write_f32(mh.cuticle_tilt);
        w.write_f32(mh.ior);
        w.write_f32(mh.multi_scatter);
    }
    if let Some(ey) = &mat.eye {
        w.write_f32_3(ey.iris_color);
        w.write_f32_3(ey.iris_outer_color);
        w.write_f32_3(ey.sclera_color);
        w.write_f32(ey.pupil_radius);
        w.write_f32(ey.iris_radius);
        w.write_f32(ey.cornea_ior);
        w.write_f32(ey.iris_depth);
        w.write_f32(ey.limbus_darkness);
        w.write_f32(ey.caustic_intensity);
        w.write_f32(ey.wetness);
    }

    w.into_inner()
}

pub(super) fn decode_material(bytes: &[u8]) -> Result<StandardMaterial, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Material);
    let blend_mode = decode_blend_mode(&mut r)?;
    let bools = r.read_u8()?;
    let ext_mask = r.read_u8()?;
    let pad = r.read_u8()?;
    if pad != 0 {
        return Err(r.corrupt("non-zero material header padding"));
    }
    let known_bools = MAT_BOOL_DEPTH_WRITE
        | MAT_BOOL_DOUBLE_SIDED
        | MAT_BOOL_WIREFRAME
        | MAT_BOOL_ALPHA_TO_COVERAGE
        | MAT_BOOL_SHADOW_CATCHER
        | MAT_BOOL_HEX_TILING;
    let known_exts = MAT_EXT_DETAIL_MAP
        | MAT_EXT_PARALLAX
        | MAT_EXT_WEATHERING
        | MAT_EXT_STRAND
        | MAT_EXT_MARSCHNER_HAIR
        | MAT_EXT_EYE;
    if (bools & !known_bools) != 0 || (ext_mask & !known_exts) != 0 {
        return Err(r.corrupt("unsupported material flags or extensions"));
    }

    let mut mat = StandardMaterial {
        blend_mode,
        depth_write: bools & MAT_BOOL_DEPTH_WRITE != 0,
        double_sided: bools & MAT_BOOL_DOUBLE_SIDED != 0,
        wireframe: bools & MAT_BOOL_WIREFRAME != 0,
        alpha_to_coverage: bools & MAT_BOOL_ALPHA_TO_COVERAGE != 0,
        shadow_catcher: bools & MAT_BOOL_SHADOW_CATCHER != 0,
        hex_tiling: bools & MAT_BOOL_HEX_TILING != 0,
        color: r.read_f32_3()?,
        metallic: r.read_f32()?,
        roughness: r.read_f32()?,
        emissive: r.read_f32()?,
        rim: r.read_f32()?,
        opacity: r.read_f32()?,
        uv_scale: r.read_f32_2()?,
        uv_offset: r.read_f32_2()?,
        albedo_map: read_tex_id(&mut r)?,
        normal_map: read_tex_id(&mut r)?,
        roughness_map: read_tex_id(&mut r)?,
        emissive_map: read_tex_id(&mut r)?,
        ao_map: read_tex_id(&mut r)?,
        normal_scale: r.read_f32()?,
        clearcoat: r.read_f32()?,
        clearcoat_roughness: r.read_f32()?,
        transmission: r.read_f32()?,
        ior: r.read_f32()?,
        thickness: r.read_f32()?,
        sheen: r.read_f32()?,
        sheen_roughness: r.read_f32()?,
        sheen_color: r.read_f32_3()?,
        ao_intensity: r.read_f32()?,
        alpha_cutoff: r.read_f32()?,
        alpha_mip_scale: r.read_f32()?,
        attenuation_color: r.read_f32_3()?,
        attenuation_distance: r.read_f32()?,
        anisotropy: r.read_f32()?,
        anisotropy_rotation: r.read_f32()?,
        iridescence: r.read_f32()?,
        iridescence_ior: r.read_f32()?,
        iridescence_thickness_range: r.read_f32_2()?,
        translucency: r.read_f32()?,
        translucency_color: r.read_f32_3()?,
        wetness: r.read_f32()?,
        glint_strength: r.read_f32()?,
        glint_density: r.read_f32()?,
        ..StandardMaterial::default()
    };

    let wind_sway = r.read_f32()?;
    let dispersion = r.read_f32()?;
    #[cfg(feature = "foliage-wind")]
    {
        mat.wind_sway = wind_sway;
    }
    #[cfg(not(feature = "foliage-wind"))]
    let _ = wind_sway;
    #[cfg(feature = "pbr-dispersion")]
    {
        mat.dispersion = dispersion;
    }
    #[cfg(not(feature = "pbr-dispersion"))]
    let _ = dispersion;

    if ext_mask & MAT_EXT_DETAIL_MAP != 0 {
        let texture = TextureId::from_raw(r.read_u32()?);
        let uv_scale = r.read_f32_2()?;
        let uv_offset = r.read_f32_2()?;
        let albedo_strength = r.read_f32()?;
        let normal_strength = r.read_f32()?;
        let masked = r.read_bool()?;
        mat.detail_map = Some(DetailMap {
            texture,
            uv_scale,
            uv_offset,
            albedo_strength,
            normal_strength,
            masked,
        });
    }
    if ext_mask & MAT_EXT_PARALLAX != 0 {
        let scale = r.read_f32()?;
        let min_steps = r.read_u32()?;
        let max_steps = r.read_u32()?;
        let fade_start = r.read_f32()?;
        let fade_end = r.read_f32()?;
        mat.parallax = Some(Parallax {
            scale,
            min_steps,
            max_steps,
            fade_start,
            fade_end,
        });
    }
    if ext_mask & MAT_EXT_WEATHERING != 0 {
        let color = r.read_f32_3()?;
        let amount = r.read_f32()?;
        let roughness = r.read_f32()?;
        let slope_min = r.read_f32()?;
        let slope_sharpness = r.read_f32()?;
        let height_min = r.read_f32()?;
        let height_fade = r.read_f32()?;
        let noise_scale = r.read_f32()?;
        let noise_strength = r.read_f32()?;
        let cavity_bias = r.read_f32()?;
        mat.weathering = Some(SurfaceWeathering {
            color,
            amount,
            roughness,
            slope_min,
            slope_sharpness,
            height_min,
            height_fade,
            noise_scale,
            noise_strength,
            cavity_bias,
        });
    }
    if ext_mask & MAT_EXT_STRAND != 0 {
        let primary_shift = r.read_f32()?;
        let primary_gloss = r.read_f32()?;
        let primary_strength = r.read_f32()?;
        let secondary_shift = r.read_f32()?;
        let secondary_gloss = r.read_f32()?;
        let secondary_tint = r.read_f32_3()?;
        let secondary_strength = r.read_f32()?;
        let velvet_fuzz = r.read_f32()?;
        let tangent_rotation = r.read_f32()?;
        #[cfg(feature = "pbr-strand")]
        {
            mat.strand = Some(crate::material::StrandParams {
                primary_shift,
                primary_gloss,
                primary_strength,
                secondary_shift,
                secondary_gloss,
                secondary_tint,
                secondary_strength,
                velvet_fuzz,
                tangent_rotation,
            });
        }
        #[cfg(not(feature = "pbr-strand"))]
        let _ = (
            primary_shift,
            primary_gloss,
            primary_strength,
            secondary_shift,
            secondary_gloss,
            secondary_tint,
            secondary_strength,
            velvet_fuzz,
            tangent_rotation,
        );
    }
    if ext_mask & MAT_EXT_MARSCHNER_HAIR != 0 {
        mat.marschner_hair = Some(
            MarschnerHairParams {
                melanin: r.read_f32()?,
                melanin_redness: r.read_f32()?,
                dye_color: r.read_f32_3()?,
                roughness: r.read_f32()?,
                azimuthal_roughness: r.read_f32()?,
                cuticle_tilt: r.read_f32()?,
                ior: r.read_f32()?,
                multi_scatter: r.read_f32()?,
            }
            .clamped(),
        );
    }
    if ext_mask & MAT_EXT_EYE != 0 {
        mat.eye = Some(
            EyeParams {
                iris_color: r.read_f32_3()?,
                iris_outer_color: r.read_f32_3()?,
                sclera_color: r.read_f32_3()?,
                pupil_radius: r.read_f32()?,
                iris_radius: r.read_f32()?,
                cornea_ior: r.read_f32()?,
                iris_depth: r.read_f32()?,
                limbus_darkness: r.read_f32()?,
                caustic_intensity: r.read_f32()?,
                wetness: r.read_f32()?,
            }
            .clamped(),
        );
    }

    r.finish()?;
    Ok(mat)
}
