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
    };

    /// Standard translucent alpha-blended (`depth_write: false`, backface-culled) pipeline key.
    pub const ALPHA: Self = Self {
        blend: GpuBlendMode::Alpha,
        depth_write: false,
        double_sided: false,
    };

    /// Standard additive glow (`depth_write: false`, backface-culled) pipeline key.
    pub const ADDITIVE: Self = Self {
        blend: GpuBlendMode::Additive,
        depth_write: false,
        double_sided: false,
    };

    /// Constructs a pipeline key from explicit `(blend, depth_write, double_sided)` flags.
    #[inline]
    pub const fn new(blend: GpuBlendMode, depth_write: bool, double_sided: bool) -> Self {
        Self {
            blend,
            depth_write,
            double_sided,
        }
    }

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
        }
    }
}
