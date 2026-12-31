//! World-space road ribbon, volcanic crater, and stone plaza decal descriptors
//! ([`TerrainDecal`], [`TerrainDecalShape`]) baked directly into [`super::VirtualTerrainConfig`]
//! clipmap virtual texture rings with zero extra per-pixel draw calls.

use crate::color::{Rgb, hex_rgb, srgb_to_linear};

/// World-space geometric shape of a [`TerrainDecal`] baked directly into the clipmap virtual
/// texture rings.
#[derive(Clone, Debug, PartialEq)]
pub enum TerrainDecalShape {
    /// Winding world-space road or trail polyline (`[x, z]` waypoints in metres) with a paved/stone
    /// core of `half_width` metres and smooth curb/gravel `shoulder_width` falloff.
    RoadRibbon {
        /// Ordered world-space `[x, z]` polyline centerline waypoints (at least 2 points).
        points: Vec<[f32; 2]>,
        /// Core half-width of the roadbed in metres (`> 0.0`).
        half_width: f32,
        /// Outer shoulder / blend width beyond `half_width` in metres (`>= 0.0`).
        shoulder_width: f32,
    },
    /// Circular volcanic scorch, impact crater, or geological basin centered at world `[x, z]`.
    Crater {
        /// World-space `[x, z]` crater center in metres.
        center: [f32; 2],
        /// Inner scorched basin floor radius in metres (`>= 0.0`).
        inner_radius: f32,
        /// Outer raised rim and ejecta falloff radius in metres (`> inner_radius`).
        outer_radius: f32,
    },
    /// Oriented rectangular stone plaza, foundation pad, or courtyard in world XZ.
    Plaza {
        /// World-space `[x, z]` plaza center in metres.
        center: [f32; 2],
        /// Local `[half_x, half_z]` core dimensions in metres (`> 0.0`).
        half_extents: [f32; 2],
        /// Counter-clockwise yaw angle around `+Y` in radians.
        yaw_rad: f32,
        /// Edge feathering width beyond `half_extents` in metres (`>= 0.0`).
        feather: f32,
    },
}

/// World-space road, crater, or plaza surface decal baked into [`super::VirtualTerrainConfig`]
/// clipmap virtual texture rings with **zero extra per-pixel draw calls**.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainDecal {
    /// World-space XZ footprint of this decal.
    pub shape: TerrainDecalShape,
    /// Primary surface albedo in linear RGB (e.g. dressed road stone, charred crater core, plaza ashlar).
    pub albedo: Rgb,
    /// Rim / shoulder / border accent albedo in linear RGB (e.g. road gravel curb, oxidized crater rim).
    pub edge_albedo: Rgb,
    /// Surface PBR roughness (`0.04..=1.0`, default `0.76`).
    pub roughness: f32,
    /// World-space procedural stone/cobble/fissure micro-pattern frequency in `1/m` (`0.0` disables).
    pub detail_scale: f32,
    /// Strength of baked normal perturbation (`0.0..=1.0`, default `0.55`).
    pub normal_strength: f32,
    /// Master blend opacity (`0.0..=1.0`, default `1.0`).
    pub opacity: f32,
}

impl TerrainDecal {
    /// Creates a dressed flagstone / cobblestone road ribbon decal along `points` with `half_width`
    /// metres core width and a `0.45 * half_width` gravel shoulder.
    #[must_use]
    pub fn road_ribbon(points: impl Into<Vec<[f32; 2]>>, half_width: f32) -> Self {
        let hw = if half_width.is_finite() {
            half_width.max(0.25)
        } else {
            3.0
        };
        Self {
            shape: TerrainDecalShape::RoadRibbon {
                points: points.into(),
                half_width: hw,
                shoulder_width: (hw * 0.45).max(0.35),
            },
            albedo: srgb_to_linear(hex_rgb(0x9a8f80)),
            edge_albedo: srgb_to_linear(hex_rgb(0x6e6253)),
            roughness: 0.74,
            detail_scale: 0.85,
            normal_strength: 0.55,
            opacity: 1.0,
        }
    }

    /// Creates a volcanic scorch / impact crater decal centered at `center` (`[x, z]` in metres).
    #[must_use]
    pub fn crater(center: [f32; 2], inner_radius: f32, outer_radius: f32) -> Self {
        let inner = if inner_radius.is_finite() {
            inner_radius.max(0.2)
        } else {
            4.0
        };
        let outer = if outer_radius.is_finite() {
            outer_radius.max(inner + 0.5)
        } else {
            inner + 4.0
        };
        Self {
            shape: TerrainDecalShape::Crater {
                center,
                inner_radius: inner,
                outer_radius: outer,
            },
            albedo: srgb_to_linear(hex_rgb(0x23201e)),
            edge_albedo: srgb_to_linear(hex_rgb(0x7c4126)),
            roughness: 0.92,
            detail_scale: 0.45,
            normal_strength: 0.78,
            opacity: 1.0,
        }
    }

    /// Creates an oriented stone plaza decal centered at `center` (`[x, z]` in metres).
    #[must_use]
    pub fn plaza(center: [f32; 2], half_extents: [f32; 2], yaw_rad: f32) -> Self {
        Self {
            shape: TerrainDecalShape::Plaza {
                center,
                half_extents,
                yaw_rad,
                feather: 1.5,
            },
            albedo: srgb_to_linear(hex_rgb(0xbcae99)),
            edge_albedo: srgb_to_linear(hex_rgb(0x7e7365)),
            roughness: 0.68,
            detail_scale: 0.70,
            normal_strength: 0.50,
            opacity: 1.0,
        }
    }

    /// Sets the primary linear RGB albedo.
    #[inline]
    #[must_use]
    pub const fn with_albedo(mut self, albedo: Rgb) -> Self {
        self.albedo = albedo;
        self
    }

    /// Sets the primary albedo from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the rim / shoulder / border linear RGB albedo.
    #[inline]
    #[must_use]
    pub const fn with_edge_albedo(mut self, edge_albedo: Rgb) -> Self {
        self.edge_albedo = edge_albedo;
        self
    }

    /// Sets the rim / shoulder / border albedo from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_edge_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.edge_albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the PBR roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets the world-space micro-pattern frequency in `1/m` (`0.0` disables procedural pavers).
    #[inline]
    #[must_use]
    pub const fn with_detail_scale(mut self, detail_scale: f32) -> Self {
        self.detail_scale = detail_scale;
        self
    }

    /// Sets the baked normal perturbation strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_normal_strength(mut self, normal_strength: f32) -> Self {
        self.normal_strength = normal_strength;
        self
    }

    /// Sets the master decal opacity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Sets `shoulder_width` if this decal is a [`TerrainDecalShape::RoadRibbon`].
    #[must_use]
    pub fn with_shoulder_width(mut self, shoulder_width: f32) -> Self {
        if let TerrainDecalShape::RoadRibbon {
            shoulder_width: ref mut sw,
            ..
        } = self.shape
        {
            *sw = if shoulder_width.is_finite() {
                shoulder_width.max(0.0)
            } else {
                0.0
            };
        }
        self
    }

    /// Sets `feather` if this decal is a [`TerrainDecalShape::Plaza`].
    #[must_use]
    pub fn with_feather(mut self, feather: f32) -> Self {
        if let TerrainDecalShape::Plaza {
            feather: ref mut f, ..
        } = self.shape
        {
            *f = if feather.is_finite() {
                feather.max(0.0)
            } else {
                0.0
            };
        }
        self
    }

    /// Returns a sanitized copy with finite positive dimensions and clamped material channels.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let clean_pt = |p: [f32; 2]| -> [f32; 2] {
            [
                if p[0].is_finite() { p[0] } else { 0.0 },
                if p[1].is_finite() { p[1] } else { 0.0 },
            ]
        };
        let clean_rgb = |c: Rgb| -> Rgb {
            [
                if c[0].is_finite() { c[0].max(0.0) } else { 0.0 },
                if c[1].is_finite() { c[1].max(0.0) } else { 0.0 },
                if c[2].is_finite() { c[2].max(0.0) } else { 0.0 },
            ]
        };
        let shape = match &self.shape {
            TerrainDecalShape::RoadRibbon {
                points,
                half_width,
                shoulder_width,
            } => {
                let hw = if half_width.is_finite() {
                    half_width.clamp(0.1, 500.0)
                } else {
                    3.0
                };
                let sw = if shoulder_width.is_finite() {
                    shoulder_width.clamp(0.0, 500.0)
                } else {
                    1.0
                };
                TerrainDecalShape::RoadRibbon {
                    points: points.iter().copied().map(clean_pt).collect(),
                    half_width: hw,
                    shoulder_width: sw,
                }
            }
            TerrainDecalShape::Crater {
                center,
                inner_radius,
                outer_radius,
            } => {
                let inner = if inner_radius.is_finite() {
                    inner_radius.clamp(0.05, 2000.0)
                } else {
                    4.0
                };
                let outer = if outer_radius.is_finite() {
                    outer_radius.clamp(inner + 0.1, 2500.0)
                } else {
                    inner + 4.0
                };
                TerrainDecalShape::Crater {
                    center: clean_pt(*center),
                    inner_radius: inner,
                    outer_radius: outer,
                }
            }
            TerrainDecalShape::Plaza {
                center,
                half_extents,
                yaw_rad,
                feather,
            } => {
                let hx = if half_extents[0].is_finite() {
                    half_extents[0].clamp(0.1, 2000.0)
                } else {
                    8.0
                };
                let hz = if half_extents[1].is_finite() {
                    half_extents[1].clamp(0.1, 2000.0)
                } else {
                    8.0
                };
                let yaw = if yaw_rad.is_finite() { *yaw_rad } else { 0.0 };
                let f = if feather.is_finite() {
                    feather.clamp(0.0, 500.0)
                } else {
                    1.0
                };
                TerrainDecalShape::Plaza {
                    center: clean_pt(*center),
                    half_extents: [hx, hz],
                    yaw_rad: yaw,
                    feather: f,
                }
            }
        };
        Self {
            shape,
            albedo: clean_rgb(self.albedo),
            edge_albedo: clean_rgb(self.edge_albedo),
            roughness: if self.roughness.is_finite() {
                self.roughness.clamp(0.04, 1.0)
            } else {
                0.76
            },
            detail_scale: if self.detail_scale.is_finite() {
                self.detail_scale.clamp(0.0, 32.0)
            } else {
                0.5
            },
            normal_strength: if self.normal_strength.is_finite() {
                self.normal_strength.clamp(0.0, 1.0)
            } else {
                0.5
            },
            opacity: if self.opacity.is_finite() {
                self.opacity.clamp(0.0, 1.0)
            } else {
                1.0
            },
        }
    }

    /// Computes a tight world-space XZ bounding box `([min_x, min_z], [max_x, max_z])` for fast
    /// `O(1)` toroidal tile/strip culling (`None` if invisible or fewer than 2 road points).
    #[must_use]
    pub fn world_aabb_xz(&self) -> Option<([f32; 2], [f32; 2])> {
        if !self.opacity.is_finite() || self.opacity <= 0.0 {
            return None;
        }
        match &self.shape {
            TerrainDecalShape::RoadRibbon {
                points,
                half_width,
                shoulder_width,
            } => {
                if points.len() < 2 {
                    return None;
                }
                let pad = half_width.max(0.0) + shoulder_width.max(0.0);
                let mut min_x = f32::INFINITY;
                let mut min_z = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_z = f32::NEG_INFINITY;
                for p in points {
                    if !p[0].is_finite() || !p[1].is_finite() {
                        continue;
                    }
                    min_x = min_x.min(p[0] - pad);
                    min_z = min_z.min(p[1] - pad);
                    max_x = max_x.max(p[0] + pad);
                    max_z = max_z.max(p[1] + pad);
                }
                if min_x <= max_x && min_z <= max_z {
                    Some(([min_x, min_z], [max_x, max_z]))
                } else {
                    None
                }
            }
            TerrainDecalShape::Crater {
                center,
                outer_radius,
                ..
            } => {
                if !center[0].is_finite() || !center[1].is_finite() || !outer_radius.is_finite() {
                    return None;
                }
                let r = outer_radius.max(0.0);
                Some((
                    [center[0] - r, center[1] - r],
                    [center[0] + r, center[1] + r],
                ))
            }
            TerrainDecalShape::Plaza {
                center,
                half_extents,
                yaw_rad,
                feather,
            } => {
                if !center[0].is_finite() || !center[1].is_finite() {
                    return None;
                }
                let hx = half_extents[0].max(0.0) + feather.max(0.0);
                let hz = half_extents[1].max(0.0) + feather.max(0.0);
                let (s, c) = if yaw_rad.is_finite() {
                    yaw_rad.sin_cos()
                } else {
                    (0.0, 1.0)
                };
                let rx = c.abs() * hx + s.abs() * hz;
                let rz = s.abs() * hx + c.abs() * hz;
                Some((
                    [center[0] - rx, center[1] - rz],
                    [center[0] + rx, center[1] + rz],
                ))
            }
        }
    }

    /// Deterministic 64-bit FNV-1a content fingerprint used by `relic-render` to detect decal list
    /// edits without re-baking unchanged virtual texture tiles every frame.
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bits: u32| {
            for b in bits.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        match &self.shape {
            TerrainDecalShape::RoadRibbon {
                points,
                half_width,
                shoulder_width,
            } => {
                mix(1);
                mix(points.len() as u32);
                mix(half_width.to_bits());
                mix(shoulder_width.to_bits());
                for p in points {
                    mix(p[0].to_bits());
                    mix(p[1].to_bits());
                }
            }
            TerrainDecalShape::Crater {
                center,
                inner_radius,
                outer_radius,
            } => {
                mix(2);
                mix(center[0].to_bits());
                mix(center[1].to_bits());
                mix(inner_radius.to_bits());
                mix(outer_radius.to_bits());
            }
            TerrainDecalShape::Plaza {
                center,
                half_extents,
                yaw_rad,
                feather,
            } => {
                mix(3);
                mix(center[0].to_bits());
                mix(center[1].to_bits());
                mix(half_extents[0].to_bits());
                mix(half_extents[1].to_bits());
                mix(yaw_rad.to_bits());
                mix(feather.to_bits());
            }
        }
        for c in self.albedo {
            mix(c.to_bits());
        }
        for c in self.edge_albedo {
            mix(c.to_bits());
        }
        mix(self.roughness.to_bits());
        mix(self.detail_scale.to_bits());
        mix(self.normal_strength.to_bits());
        mix(self.opacity.to_bits());
        h
    }
}

/// Deterministic 64-bit FNV-1a fingerprint over a slice of [`TerrainDecal`]s.
#[must_use]
pub fn hash_terrain_decals(decals: &[TerrainDecal]) -> u64 {
    let mut h: u64 = 0x8422_2325_cbf2_9ce4 ^ (decals.len() as u64);
    for d in decals {
        h ^= d.content_hash();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_decal_aabbs_and_hashes_are_tight_and_deterministic() {
        let road = TerrainDecal::road_ribbon([[0.0, 0.0], [40.0, -20.0]], 4.0)
            .with_shoulder_width(1.5)
            .with_albedo_hex(0xa29583);
        let (lo, hi) = road.world_aabb_xz().expect("valid road aabb");
        assert!((lo[0] - -5.5).abs() < 1e-5);
        assert!((hi[0] - 45.5).abs() < 1e-5);
        assert!((lo[1] - -25.5).abs() < 1e-5);
        assert!((hi[1] - 5.5).abs() < 1e-5);

        let road_same = TerrainDecal::road_ribbon([[0.0, 0.0], [40.0, -20.0]], 4.0)
            .with_shoulder_width(1.5)
            .with_albedo_hex(0xa29583);
        assert_eq!(road.content_hash(), road_same.content_hash());

        let crater = TerrainDecal::crater([12.0, -18.0], 6.0, 14.0);
        let (clo, chi) = crater.world_aabb_xz().expect("valid crater aabb");
        assert_eq!(clo, [-2.0, -32.0]);
        assert_eq!(chi, [26.0, -4.0]);
        assert_ne!(road.content_hash(), crater.content_hash());

        let plaza = TerrainDecal::plaza([0.0, 0.0], [10.0, 6.0], 0.0).with_feather(2.0);
        let (plo, phi) = plaza.world_aabb_xz().expect("valid plaza aabb");
        assert_eq!(plo, [-12.0, -8.0]);
        assert_eq!(phi, [12.0, 8.0]);
    }
}
