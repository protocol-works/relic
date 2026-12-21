//! Pipeline permutations of the mesh passes: [`GpuBlendMode`] and [`MeshPipelineKey`].

/// Color attachment blending mode for [`super::InstancedMeshPass`] and [`crate::ShaderPass`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuBlendMode {
    /// Fully opaque surface (`blend: None`).
    #[default]
    Opaque,
    /// Straight-alpha blending ([`wgpu::BlendState::ALPHA_BLENDING`]).
    Alpha,
    /// Additive glow blending (`src.rgb * src.a + dst.rgb`).
    Additive,
}

impl GpuBlendMode {
    pub(crate) const fn to_blend_state(self) -> Option<wgpu::BlendState> {
        match self {
            Self::Opaque => None,
            Self::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            Self::Additive => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Opaque => 0,
            Self::Alpha => 1,
            Self::Additive => 2,
        }
    }

    #[cfg(test)]
    const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Opaque,
            1 => Self::Alpha,
            _ => Self::Additive,
        }
    }
}

/// Pipeline permutation key combining [`GpuBlendMode`], depth writing, and backface culling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshPipelineKey {
    /// Color attachment blend mode.
    pub blend: GpuBlendMode,
    /// Whether fragments write their depth to the depth attachment.
    pub depth_write: bool,
    /// When `true`, disables backface culling (`cull_mode: None`) and flips back-facing normals.
    pub double_sided: bool,
    /// When `true`, alpha-cutout edges become multisample coverage instead of a hard discard
    /// (see [`Self::with_alpha_to_coverage`]).
    pub alpha_to_coverage: bool,
    /// When `true`, the lit shader reads the material's detail map and parallax height (see
    /// [`Self::with_surface_detail`]).
    pub surface_detail: bool,
}

impl Default for MeshPipelineKey {
    fn default() -> Self {
        Self::OPAQUE
    }
}

impl MeshPipelineKey {
    /// Standard opaque, depth-writing, backface-culled mesh pipeline key.
    pub const OPAQUE: Self = Self {
        blend: GpuBlendMode::Opaque,
        depth_write: true,
        double_sided: false,
        alpha_to_coverage: false,
        surface_detail: false,
    };

    /// Standard translucent alpha-blended (`depth_write: false`, backface-culled) pipeline key.
    pub const ALPHA: Self = Self {
        blend: GpuBlendMode::Alpha,
        depth_write: false,
        double_sided: false,
        alpha_to_coverage: false,
        surface_detail: false,
    };

    /// Standard additive glow (`depth_write: false`, backface-culled) pipeline key.
    pub const ADDITIVE: Self = Self {
        blend: GpuBlendMode::Additive,
        depth_write: false,
        double_sided: false,
        alpha_to_coverage: false,
        surface_detail: false,
    };

    /// Constructs a pipeline key from explicit `(blend, depth_write, double_sided)` flags.
    #[inline]
    pub const fn new(blend: GpuBlendMode, depth_write: bool, double_sided: bool) -> Self {
        Self {
            blend,
            depth_write,
            double_sided,
            alpha_to_coverage: false,
            surface_detail: false,
        }
    }

    /// Draws alpha-cutout edges as multisample coverage: the lit mesh shader sharpens the
    /// alpha around the instance's cutoff and the pipeline enables alpha-to-coverage, so the
    /// target's resolve anti-aliases the edge.
    ///
    /// [`super::InstancedMeshPass`], [`crate::SkinnedMeshPass`], and [`crate::VatMeshPass`] honour
    /// it on opaque pipelines whose target is multisampled and fall back to the hard discard
    /// elsewhere; the custom-shader pass ignores it.
    #[inline]
    #[must_use]
    pub const fn with_alpha_to_coverage(mut self, alpha_to_coverage: bool) -> Self {
        self.alpha_to_coverage = alpha_to_coverage;
        self
    }

    /// Shades with the surface-detail variant of the lit shader, which reads the material's
    /// [`relic_core::DetailMap`] and [`relic_core::Parallax`] from a `@group(2)` bind group the
    /// renderer keeps per material. Without it the shader takes no extra samples and binds no
    /// third group. An [`super::InstancedMeshPass`] drawn by hand with this key gets detail with
    /// both layers off.
    ///
    /// [`super::InstancedMeshPass`] honours it; the skinned, vertex-animated and custom-shader
    /// passes ignore it.
    #[inline]
    #[must_use]
    pub const fn with_surface_detail(mut self, surface_detail: bool) -> Self {
        self.surface_detail = surface_detail;
        self
    }

    /// Whether a target with `samples` samples per pixel draws this key with coverage edges.
    #[inline]
    pub(crate) const fn covers(self, samples: u32) -> bool {
        self.alpha_to_coverage && samples > 1 && matches!(self.blend, GpuBlendMode::Opaque)
    }

    /// Number of distinct [`Self::index`] values: three blends, with and without depth
    /// writing, single- and double-sided.
    pub(crate) const KEY_COUNT: usize = 12;

    /// Position of the key's blend, depth writing and culling in `0..Self::KEY_COUNT`.
    pub(crate) const fn index(self) -> usize {
        let blend_i = self.blend.index();
        let dw_i = if self.depth_write { 0 } else { 1 };
        let ds_i = if self.double_sided { 1 } else { 0 };
        blend_i * 4 + dw_i * 2 + ds_i
    }

    #[cfg(test)]
    pub(crate) const fn from_index(idx: usize) -> Self {
        let blend = GpuBlendMode::from_index(idx / 4);
        let dw_i = (idx / 2) % 2;
        let ds_i = idx % 2;
        Self {
            blend,
            depth_write: dw_i == 0,
            double_sided: ds_i == 1,
            alpha_to_coverage: false,
            surface_detail: false,
        }
    }
}
