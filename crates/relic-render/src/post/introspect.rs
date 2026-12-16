//! Read-only queries about which optional [`EffectComposer`] targets and pipelines exist.

use super::EffectComposer;

impl EffectComposer {
    /// Returns `true` if half-resolution SSAO attachments are currently allocated on the GPU.
    #[inline]
    pub fn has_ssao_attachments(&self) -> bool {
        self.attachments.ssao.is_some()
    }

    /// Returns `true` if the HDR bloom mip pyramid is currently allocated on the GPU.
    #[inline]
    pub fn has_bloom_attachments(&self) -> bool {
        self.attachments.bloom.is_some()
    }

    /// Returns `true` if the tone-mapped LDR intermediate read by FXAA or SMAA is currently
    /// allocated on the GPU.
    #[inline]
    pub fn has_fxaa_attachments(&self) -> bool {
        self.attachments.fxaa.is_some()
    }

    /// Returns `true` if the `R8Unorm` outline mask + depth textures are currently allocated.
    #[inline]
    pub fn has_outline_attachments(&self) -> bool {
        self.attachments.outline.is_some()
    }

    /// Returns `true` if either `1×` or `4×` MSAA SSAO render pipelines have been compiled.
    #[inline]
    pub fn has_ssao_pipelines(&self) -> bool {
        self.ssao_1x.get().is_some() || self.ssao_msaa.get().is_some()
    }

    /// Returns `true` if outline mask or overlay render pipelines have been compiled.
    #[inline]
    pub fn has_outline_pipelines(&self) -> bool {
        self.outline_mask_pipeline.get().is_some()
            || self.outline_1x.is_some()
            || self.outline_msaa.is_some()
    }

    /// Estimated GPU memory in bytes of currently allocated optional post-processing attachments
    /// (SSAO, Bloom, FXAA, Outline mask/depth, and the lazy contact-shadow, SSR, light-shaft, bokeh, and
    /// SMAA targets, excluding the base [`Self::hdr_target`]).
    pub fn estimated_post_attachment_bytes(&self) -> u64 {
        let mut total = 0_u64;
        if let Some(s) = &self.attachments.ssao {
            total += u64::from(s.width) * u64::from(s.height) * super::ssao::SSAO_BYTES_PER_TEXEL;
        }
        if let Some(b) = &self.attachments.bloom {
            for m in &b.bloom_mips {
                total += u64::from(m.width) * u64::from(m.height) * 8;
            }
        }
        if let Some(f) = &self.attachments.fxaa {
            total += u64::from(f.width) * u64::from(f.height) * 4;
        }
        if let Some(o) = &self.attachments.outline {
            // R8Unorm mask (1 Bpp) + Depth32Float (4 Bpp).
            total += u64::from(o.width) * u64::from(o.height) * 5;
        }
        total + self.lazy.bytes()
    }
}
