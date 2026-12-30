//! Pre-baked `MeshletDag` binary section codec (`--features meshlets`) plus feature-independent
//! [`MeshletSummary`] header inspection so CLI tools can inspect `.relicpack` bundles in any build.

use glam::Vec3;

use super::wire::ByteReader;
use super::{BundleEntryKind, BundleError};
use crate::raycast::Aabb;

#[cfg(feature = "meshlets")]
use super::wire::ByteWriter;
#[cfg(feature = "meshlets")]
use crate::geometry::Vertex;
#[cfg(feature = "meshlets")]
use crate::meshlet::{
    MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, MeshletCluster, MeshletDag, MeshletGroup,
};

/// Feature-independent header summary of a [`BundleEntryKind::MeshletDag`] section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletSummary {
    /// Total deduplicated cluster-local vertices across all LOD levels.
    pub vertex_count: u32,
    /// Total triangles stored across all LOD levels (`index_count / 3`).
    pub total_dag_triangles: u32,
    /// Total clusters across leaf, intermediate, and root LOD levels.
    pub cluster_count: u32,
    /// Total simplification groups.
    pub group_count: u32,
    /// Number of full-resolution LOD-0 leaf clusters.
    pub leaf_cluster_count: u32,
    /// Full-resolution LOD-0 triangle count.
    pub leaf_triangle_count: u32,
    /// Highest (coarsest) LOD level in the DAG.
    pub max_lod_level: u32,
    /// Optional local-space bounding box of the source mesh.
    pub local_aabb: Option<Aabb>,
}

pub(super) fn inspect_meshlet_summary(bytes: &[u8]) -> Result<MeshletSummary, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::MeshletDag);
    let vertex_count = r.read_u32()?;
    let index_count = r.read_u32()?;
    if !index_count.is_multiple_of(3) {
        return Err(r.corrupt(format!(
            "MeshletDag index_count {index_count} is not divisible by 3"
        )));
    }
    let cluster_count = r.read_u32()?;
    let group_count = r.read_u32()?;
    let leaf_cluster_count = r.read_u32()?;
    let leaf_triangle_count = r.read_u32()?;
    let max_lod_level = r.read_u32()?;
    let has_aabb = r.read_bool()?;
    let local_aabb = if has_aabb {
        let min = Vec3::from(r.read_f32_3()?);
        let max = Vec3::from(r.read_f32_3()?);
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Err(r.corrupt("invalid MeshletDag local_aabb"));
        }
        Some(Aabb::new(min, max))
    } else {
        None
    };
    if leaf_cluster_count > cluster_count {
        return Err(r.corrupt("leaf_cluster_count exceeds cluster_count"));
    }
    Ok(MeshletSummary {
        vertex_count,
        total_dag_triangles: index_count / 3,
        cluster_count,
        group_count,
        leaf_cluster_count,
        leaf_triangle_count,
        max_lod_level,
        local_aabb,
    })
}

#[cfg(feature = "meshlets")]
pub(super) fn encode_meshlet_dag(dag: &MeshletDag) -> Result<Vec<u8>, BundleError> {
    if !dag.indices.len().is_multiple_of(3) {
        return Err(BundleError::InvalidInput(
            "MeshletDag indices length is not divisible by 3".into(),
        ));
    }
    let cap = 64
        + dag.vertices.len() * 32
        + dag.indices.len() * 4
        + dag.clusters.len() * 84
        + dag.groups.len() * 48;
    let mut w = ByteWriter::with_capacity(cap);

    w.write_u32(dag.vertices.len() as u32);
    w.write_u32(dag.indices.len() as u32);
    w.write_u32(dag.clusters.len() as u32);
    w.write_u32(dag.groups.len() as u32);
    w.write_u32(dag.leaf_cluster_count);
    w.write_u32(dag.leaf_triangle_count);
    w.write_u32(dag.max_lod_level);

    let aabb = dag
        .local_aabb
        .filter(|b| b.min.is_finite() && b.max.is_finite() && b.min.cmple(b.max).all());
    w.write_bool(aabb.is_some());
    if let Some(b) = aabb {
        w.write_f32_3(b.min.to_array());
        w.write_f32_3(b.max.to_array());
    }

    for v in &dag.vertices {
        w.write_f32_3(v.pos);
        w.write_f32_3(v.normal);
        w.write_f32_2(v.uv);
    }
    for &idx in &dag.indices {
        w.write_u32(idx);
    }
    for c in &dag.clusters {
        w.write_u32(c.id);
        w.write_u32(c.lod_level);
        w.write_u32(c.group_id);
        w.write_opt_u32(c.parent_group);
        w.write_u32(c.vertex_offset);
        w.write_u32(c.vertex_count);
        w.write_u32(c.index_offset);
        w.write_u32(c.triangle_count);
        w.write_f32_3(c.bound_center);
        w.write_f32(c.bound_radius);
        w.write_f32_3(c.cone_axis);
        w.write_f32(c.cone_cutoff);
        w.write_f32_4(c.lod_bound);
        w.write_f32(c.lod_error);
        w.write_f32_4(c.parent_bound);
        w.write_f32(c.parent_error);
    }
    for g in &dag.groups {
        w.write_u32(g.id);
        w.write_u32(g.lod_level);
        w.write_u32(g.clusters.start);
        w.write_u32(g.clusters.end);
        w.write_f32_4(g.bound);
        w.write_f32(g.error);
        w.write_u32(g.children.len() as u32);
        for &child in &g.children {
            w.write_u32(child);
        }
    }

    Ok(w.into_inner())
}

#[cfg(feature = "meshlets")]
pub(super) fn decode_meshlet_dag(bytes: &[u8]) -> Result<MeshletDag, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::MeshletDag);
    let vcount = r.read_u32()? as usize;
    let icount = r.read_u32()? as usize;
    if !icount.is_multiple_of(3) {
        return Err(r.corrupt(format!("index_count {icount} is not divisible by 3")));
    }
    let ccount = r.read_u32()? as usize;
    let gcount = r.read_u32()? as usize;
    let leaf_cluster_count = r.read_u32()?;
    let leaf_triangle_count = r.read_u32()?;
    let max_lod_level = r.read_u32()?;
    if (leaf_cluster_count as usize) > ccount {
        return Err(r.corrupt("leaf_cluster_count exceeds cluster_count"));
    }

    let has_aabb = r.read_bool()?;
    let local_aabb = if has_aabb {
        let min = Vec3::from(r.read_f32_3()?);
        let max = Vec3::from(r.read_f32_3()?);
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Err(r.corrupt("invalid MeshletDag local_aabb"));
        }
        Some(Aabb::new(min, max))
    } else {
        None
    };

    r.ensure_items(vcount, 32)?;
    let mut vertices = Vec::with_capacity(vcount);
    for _ in 0..vcount {
        let pos = r.read_f32_3()?;
        let normal = r.read_f32_3()?;
        let uv = r.read_f32_2()?;
        vertices.push(Vertex::new(pos, normal, uv));
    }

    r.ensure_items(icount, 4)?;
    let mut indices = Vec::with_capacity(icount);
    for _ in 0..icount {
        let idx = r.read_u32()?;
        if (idx as usize) >= vcount {
            return Err(r.corrupt(format!(
                "MeshletDag index {idx} out of bounds for {vcount} vertices"
            )));
        }
        indices.push(idx);
    }

    r.ensure_items(ccount, 84)?;
    let mut clusters = Vec::with_capacity(ccount);
    for expected_id in 0..ccount {
        let id = r.read_u32()?;
        if id as usize != expected_id {
            return Err(r.corrupt(format!("cluster id {id} does not match slot {expected_id}")));
        }
        let lod_level = r.read_u32()?;
        if lod_level > max_lod_level {
            return Err(r.corrupt("cluster lod_level exceeds max_lod_level"));
        }
        let group_id = r.read_u32()?;
        if (group_id as usize) >= gcount {
            return Err(r.corrupt("cluster group_id out of bounds"));
        }
        let parent_group = r.read_opt_u32()?;
        if let Some(pg) = parent_group
            && (pg as usize) >= gcount
        {
            return Err(r.corrupt("cluster parent_group out of bounds"));
        }
        let vertex_offset = r.read_u32()?;
        let vertex_count = r.read_u32()?;
        if vertex_count == 0
            || (vertex_count as usize) > MAX_MESHLET_VERTICES
            || (vertex_offset as usize).saturating_add(vertex_count as usize) > vcount
        {
            return Err(r.corrupt("cluster vertex range out of bounds"));
        }
        let index_offset = r.read_u32()?;
        let triangle_count = r.read_u32()?;
        let tri_indices = (triangle_count as usize).saturating_mul(3);
        if triangle_count == 0
            || (triangle_count as usize) > MAX_MESHLET_TRIANGLES
            || (index_offset as usize).saturating_add(tri_indices) > icount
        {
            return Err(r.corrupt("cluster index range out of bounds"));
        }
        let bound_center = r.read_f32_3()?;
        let bound_radius = r.read_f32()?;
        let cone_axis = r.read_f32_3()?;
        let cone_cutoff = r.read_f32()?;
        let lod_bound = r.read_f32_4()?;
        let lod_error = r.read_f32()?;
        let parent_bound = r.read_f32_4()?;
        let parent_error = r.read_f32()?;

        clusters.push(MeshletCluster {
            id,
            lod_level,
            group_id,
            parent_group,
            vertex_offset,
            vertex_count,
            index_offset,
            triangle_count,
            bound_center,
            bound_radius,
            cone_axis,
            cone_cutoff,
            lod_bound,
            lod_error,
            parent_bound,
            parent_error,
        });
    }

    // Minimum wire footprint per group: 4*4 + 20 + 4 = 40 bytes.
    r.ensure_items(gcount, 40)?;
    let mut groups = Vec::with_capacity(gcount);
    for expected_id in 0..gcount {
        let id = r.read_u32()?;
        if id as usize != expected_id {
            return Err(r.corrupt(format!("group id {id} does not match slot {expected_id}")));
        }
        let lod_level = r.read_u32()?;
        let start = r.read_u32()?;
        let end = r.read_u32()?;
        if start > end || (end as usize) > ccount {
            return Err(r.corrupt("group cluster range out of bounds"));
        }
        let bound = r.read_f32_4()?;
        let error = r.read_f32()?;
        let child_count = r.read_u32()? as usize;
        r.ensure_items(child_count, 4)?;
        let mut children = Vec::with_capacity(child_count);
        for _ in 0..child_count {
            let cid = r.read_u32()?;
            if (cid as usize) >= ccount {
                return Err(r.corrupt("group child cluster id out of bounds"));
            }
            children.push(cid);
        }
        groups.push(MeshletGroup {
            id,
            lod_level,
            clusters: start..end,
            children,
            bound,
            error,
        });
    }

    r.finish()?;

    Ok(MeshletDag {
        id: crate::meshlet::next_meshlet_dag_id(),
        vertices,
        indices,
        clusters,
        groups,
        local_aabb,
        leaf_cluster_count,
        leaf_triangle_count,
        max_lod_level,
    })
}
