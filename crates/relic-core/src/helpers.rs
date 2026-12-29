//! Three.js-style 3D debug wireframe visualizers ([`BoxHelper`], [`SkeletonHelper`],
//! [`LightHelper`], and [`BvhHelper`]) producing world-space [`LineSegments`].

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Mat4, Vec3};

use crate::area_light::{DiscAreaLight, RectAreaLight, TubeAreaLight};
use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::MeshData;
use crate::material::{DirectionalLight, PointLight, SpotLight};
use crate::raycast::Aabb;
use crate::scene::NodeId;
use crate::world::{LineSegments, LineVertexData, Scene};

/// Appends the 12 undirected edges of an 8-corner hexahedron `corners` (`[c000, c100, c110, c010, c001, c101, c111, c011]`).
#[inline]
fn push_box_corners(corners: &[Vec3; 8], color: [f32; 4], out: &mut Vec<LineVertexData>) {
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in EDGES {
        out.push(LineVertexData::new(corners[i], color));
        out.push(LineVertexData::new(corners[j], color));
    }
}

#[inline]
fn aabb_corners(aabb: Aabb) -> [Vec3; 8] {
    let lo = aabb.min.min(aabb.max);
    let hi = aabb.min.max(aabb.max);
    [
        Vec3::new(lo.x, lo.y, lo.z),
        Vec3::new(hi.x, lo.y, lo.z),
        Vec3::new(hi.x, hi.y, lo.z),
        Vec3::new(lo.x, hi.y, lo.z),
        Vec3::new(lo.x, lo.y, hi.z),
        Vec3::new(hi.x, lo.y, hi.z),
        Vec3::new(hi.x, hi.y, hi.z),
        Vec3::new(lo.x, hi.y, hi.z),
    ]
}

#[inline]
fn orthonormal_basis(axis: Vec3) -> (Vec3, Vec3, Vec3) {
    let forward = axis.normalize_or(Vec3::NEG_Y);
    let hint = if forward.y.abs() < 0.95 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let right = hint.cross(forward).normalize_or(Vec3::X);
    let up = forward.cross(right).normalize_or(Vec3::Z);
    (right, up, forward)
}

#[inline]
fn normalize_light_rgba(linear_rgb: [f32; 3], opacity: f32) -> [f32; 4] {
    let clean = [
        if linear_rgb[0].is_finite() {
            linear_rgb[0].max(0.0)
        } else {
            1.0
        },
        if linear_rgb[1].is_finite() {
            linear_rgb[1].max(0.0)
        } else {
            1.0
        },
        if linear_rgb[2].is_finite() {
            linear_rgb[2].max(0.0)
        } else {
            1.0
        },
    ];
    let peak = clean[0].max(clean[1]).max(clean[2]);
    let rgb = if peak < 0.05 {
        [1.0, 1.0, 1.0]
    } else if peak > 1.0 {
        let inv = 1.0 / peak;
        [clean[0] * inv, clean[1] * inv, clean[2] * inv]
    } else {
        clean
    };
    [rgb[0], rgb[1], rgb[2], opacity.clamp(0.0, 1.0)]
}

fn push_circle(
    center: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
    radius: f32,
    segments: u32,
    color: [f32; 4],
    out: &mut Vec<LineVertexData>,
) {
    let segs = segments.max(6);
    let r = radius.abs();
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let p0 = center + (u_axis * c0 + v_axis * s0) * r;
        let p1 = center + (u_axis * c1 + v_axis * s1) * r;
        out.push(LineVertexData::new(p0, color));
        out.push(LineVertexData::new(p1, color));
    }
}

/// Three.js-style axis-aligned bounding-box wireframe helper (`THREE.BoxHelper` analogue).
#[derive(Clone, Copy, Debug)]
pub struct BoxHelper;

impl BoxHelper {
    /// Emits the 12 world-space wireframe edges of `aabb` colored with sRGB `hex_srgb` and `opacity`.
    pub fn from_aabb(aabb: Aabb, hex_srgb: u32, opacity: f32) -> LineSegments {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        let color = [r, g, b, opacity.clamp(0.0, 1.0)];
        let corners = aabb_corners(aabb);
        let mut vertices = Vec::with_capacity(24);
        push_box_corners(&corners, color, &mut vertices);
        LineSegments::from_colored_vertices(vertices).with_name("box_helper")
    }

    /// Computes the exact world-space [`Aabb`] of a [`crate::Mesh`], [`crate::SkinnedMesh`],
    /// [`crate::Lod`], or non-empty [`crate::Group`] attached to `node` and emits its 12 edges.
    pub fn for_node(scene: &Scene, node: NodeId, hex_srgb: u32) -> Option<LineSegments> {
        Self::for_node_with_opacity(scene, node, hex_srgb, 1.0)
    }

    /// Variant of [`Self::for_node`] with explicit `opacity` (`0.0..=1.0`).
    pub fn for_node_with_opacity(
        scene: &Scene,
        node: NodeId,
        hex_srgb: u32,
        opacity: f32,
    ) -> Option<LineSegments> {
        let aabb = scene.node_world_aabb(node)?;
        Some(Self::from_aabb(aabb, hex_srgb, opacity))
    }
}

/// Three.js-style skeletal hierarchy debug visualizer (`THREE.SkeletonHelper` analogue).
#[derive(Clone, Copy, Debug)]
pub struct SkeletonHelper;

impl SkeletonHelper {
    /// Builds world-space bone links and 3-axis joint crosshairs for the [`crate::SkinnedMesh`]
    /// attached to `skinned_node`.
    ///
    /// Returns `None` if `skinned_node` has no [`crate::SkinnedMeshEntry`] or has zero joints.
    pub fn for_skinned_node(
        scene: &Scene,
        skinned_node: NodeId,
        bone_hex: u32,
        joint_hex: u32,
    ) -> Option<LineSegments> {
        let entry = scene.skinned_mesh(skinned_node)?;
        let count = entry.skeleton.joint_count();
        Self::from_joints(scene, &entry.skeleton.joints[..count], bone_hex, joint_hex)
    }

    /// Builds world-space bone links and 3-axis joint crosshairs over an explicit slice of
    /// `joints` inside `scene`.
    pub fn from_joints(
        scene: &Scene,
        joints: &[NodeId],
        bone_hex: u32,
        joint_hex: u32,
    ) -> Option<LineSegments> {
        if joints.is_empty() {
            return None;
        }
        let graph = scene.graph();
        let worlds = graph.world_matrices();
        let [br, bg, bb] = srgb_to_linear(hex_rgb(bone_hex));
        let [jr, jg, jb] = srgb_to_linear(hex_rgb(joint_hex));
        let bone_color = [br, bg, bb, 1.0];
        let joint_color = [jr, jg, jb, 1.0];

        let mut vertices = Vec::with_capacity(joints.len() * 8);
        let mut total_bone_len = 0.0_f32;
        let mut bone_links = 0_u32;

        for &joint in joints {
            if graph.node(joint).is_none() {
                continue;
            }
            let child_world = worlds.get(joint.index()).copied().unwrap_or(Mat4::IDENTITY);
            let child_pos = child_world.transform_point3(Vec3::ZERO);

            let mut cur = graph.node(joint).and_then(|n| n.parent);
            while let Some(anc) = cur {
                if joints.contains(&anc) {
                    let parent_world = worlds.get(anc.index()).copied().unwrap_or(Mat4::IDENTITY);
                    let parent_pos = parent_world.transform_point3(Vec3::ZERO);
                    vertices.push(LineVertexData::new(parent_pos, bone_color));
                    vertices.push(LineVertexData::new(child_pos, bone_color));
                    total_bone_len += parent_pos.distance(child_pos);
                    bone_links += 1;
                    break;
                }
                cur = graph.node(anc).and_then(|n| n.parent);
            }
        }

        let cross_radius = if bone_links > 0 {
            ((total_bone_len / bone_links as f32) * 0.14).clamp(0.02, 0.5)
        } else {
            0.08
        };

        for &joint in joints {
            if graph.node(joint).is_none() {
                continue;
            }
            let world = worlds.get(joint.index()).copied().unwrap_or(Mat4::IDENTITY);
            let pos = world.transform_point3(Vec3::ZERO);
            let ax = world.x_axis.truncate().normalize_or(Vec3::X) * cross_radius;
            let ay = world.y_axis.truncate().normalize_or(Vec3::Y) * cross_radius;
            let az = world.z_axis.truncate().normalize_or(Vec3::Z) * cross_radius;
            for offset in [ax, ay, az] {
                vertices.push(LineVertexData::new(pos - offset, joint_color));
                vertices.push(LineVertexData::new(pos + offset, joint_color));
            }
        }

        if vertices.is_empty() {
            return None;
        }
        Some(LineSegments::from_colored_vertices(vertices).with_name("skeleton_helper"))
    }
}

/// Three.js-style 3D light gizmo wireframes (`DirectionalLightHelper`, `SpotLightHelper`,
/// `PointLightHelper`, and `RectAreaLightHelper` analogues).
#[derive(Clone, Copy, Debug)]
pub struct LightHelper;

impl LightHelper {
    /// Builds a directional light gizmo centered at `origin` of world `size`, pointing along the
    /// light's incoming ray travel direction (`-light.direction`).
    pub fn directional(origin: Vec3, light: &DirectionalLight, size: f32) -> LineSegments {
        let color = normalize_light_rgba(light.color, 1.0);
        let s = size.abs().max(0.05);
        let half = s * 0.5;
        let shine_dir = (-light.direction).normalize_or(Vec3::NEG_Y);
        let (right, up, forward) = orthonormal_basis(shine_dir);

        let mut vertices = Vec::with_capacity(48);
        // Planar emitter diamond & square frame perpendicular to beam direction.
        let c0 = origin + (-right - up) * half;
        let c1 = origin + (right - up) * half;
        let c2 = origin + (right + up) * half;
        let c3 = origin + (-right + up) * half;
        for (a, b) in [(c0, c1), (c1, c2), (c2, c3), (c3, c0)] {
            vertices.push(LineVertexData::new(a, color));
            vertices.push(LineVertexData::new(b, color));
        }

        let d0 = origin - right * half;
        let d1 = origin - up * half;
        let d2 = origin + right * half;
        let d3 = origin + up * half;
        for (a, b) in [(d0, d1), (d1, d2), (d2, d3), (d3, d0)] {
            vertices.push(LineVertexData::new(a, color));
            vertices.push(LineVertexData::new(b, color));
        }

        // Central directional arrow + 4 parallel beam guide rays.
        let tip = origin + forward * (s * 1.5);
        vertices.push(LineVertexData::new(origin, color));
        vertices.push(LineVertexData::new(tip, color));
        let head_base = tip - forward * (s * 0.28);
        let fin_r = s * 0.14;
        for fin in [right * fin_r, -right * fin_r, up * fin_r, -up * fin_r] {
            vertices.push(LineVertexData::new(tip, color));
            vertices.push(LineVertexData::new(head_base + fin, color));
        }
        for corner in [c0, c1, c2, c3] {
            vertices.push(LineVertexData::new(corner, color));
            vertices.push(LineVertexData::new(corner + forward * (s * 0.85), color));
        }

        LineSegments::from_colored_vertices(vertices).with_name("directional_light_helper")
    }

    /// Builds a rectangular area light gizmo (the `RectAreaLightHelper` analogue): the panel
    /// outline, its diagonals, and a short arrow along the direction it shines.
    pub fn rect_area(light: &RectAreaLight) -> LineSegments {
        let color = normalize_light_rgba(light.color, 1.0);
        let corners = light.corners();
        let mut vertices = Vec::with_capacity(22);
        for i in 0..4 {
            vertices.push(LineVertexData::new(corners[i], color));
            vertices.push(LineVertexData::new(corners[(i + 1) % 4], color));
        }
        for (a, b) in [(0, 2), (1, 3)] {
            vertices.push(LineVertexData::new(corners[a], color));
            vertices.push(LineVertexData::new(corners[b], color));
        }

        let forward = light.direction();
        let (half_width, half_height) = light.half_axes();
        let reach = light.width.min(light.height) * 0.5;
        let tip = light.position + forward * reach;
        vertices.push(LineVertexData::new(light.position, color));
        vertices.push(LineVertexData::new(tip, color));
        let head_base = tip - forward * (reach * 0.3);
        for fin in [half_width, -half_width, half_height, -half_height] {
            vertices.push(LineVertexData::new(tip, color));
            vertices.push(LineVertexData::new(
                head_base + fin.normalize_or_zero() * (reach * 0.15),
                color,
            ));
        }

        LineSegments::from_colored_vertices(vertices).with_name("rect_area_light_helper")
    }

    /// Builds a circular disc area light gizmo: a 32-segment perimeter circle, two orthogonal
    /// diameters, and a short directional arrow along [`DiscAreaLight::direction`] (on both faces
    /// when [`DiscAreaLight::two_sided`] is `true`).
    pub fn disc_area(light: &DiscAreaLight) -> LineSegments {
        let color = normalize_light_rgba(light.color, 1.0);
        let forward = light.direction();
        let (half_x, half_y) = light.half_axes();
        let radius = half_x.length().max(0.01);
        let u_axis = half_x / radius;
        let v_axis = half_y / radius;

        let mut vertices = Vec::with_capacity(88);
        push_circle(
            light.position,
            u_axis,
            v_axis,
            radius,
            32,
            color,
            &mut vertices,
        );
        vertices.push(LineVertexData::new(light.position - half_x, color));
        vertices.push(LineVertexData::new(light.position + half_x, color));
        vertices.push(LineVertexData::new(light.position - half_y, color));
        vertices.push(LineVertexData::new(light.position + half_y, color));

        let reach = radius.max(0.05);
        let mut push_arrow = |dir: Vec3| {
            let tip = light.position + dir * reach;
            vertices.push(LineVertexData::new(light.position, color));
            vertices.push(LineVertexData::new(tip, color));
            let head_base = tip - dir * (reach * 0.3);
            for fin in [u_axis, -u_axis, v_axis, -v_axis] {
                vertices.push(LineVertexData::new(tip, color));
                vertices.push(LineVertexData::new(head_base + fin * (reach * 0.15), color));
            }
        };
        push_arrow(forward);
        if light.two_sided {
            push_arrow(-forward);
        }

        LineSegments::from_colored_vertices(vertices).with_name("disc_area_light_helper")
    }

    /// Builds a capsule / tube area light gizmo: end-cap rings at [`TubeAreaLight::start`] and
    /// [`TubeAreaLight::end`], 4 longitudinal side rails, and hemispherical end-cap arcs.
    pub fn tube_area(light: &TubeAreaLight) -> LineSegments {
        let color = normalize_light_rgba(light.color, 1.0);
        let axis = light.unit_axis();
        let (u_axis, v_axis, _) = orthonormal_basis(axis);
        let r = light.radius.abs().max(0.01);
        let (start, end) = light.endpoints();

        let mut vertices = Vec::with_capacity(176);
        push_circle(start, u_axis, v_axis, r, 24, color, &mut vertices);
        if start.distance_squared(end) > 1e-8 {
            push_circle(end, u_axis, v_axis, r, 24, color, &mut vertices);
            for radial in [u_axis * r, -u_axis * r, v_axis * r, -v_axis * r] {
                vertices.push(LineVertexData::new(start + radial, color));
                vertices.push(LineVertexData::new(end + radial, color));
            }
        }
        // Outward hemispherical arcs at both capsule ends.
        const CAP_STEPS: u32 = 12;
        for (cap_center, outward) in [(start, -axis), (end, axis)] {
            for plane_axis in [u_axis, v_axis] {
                for i in 0..CAP_STEPS {
                    let a0 = (i as f32 / CAP_STEPS as f32) * std::f32::consts::PI;
                    let a1 = ((i + 1) as f32 / CAP_STEPS as f32) * std::f32::consts::PI;
                    let (s0, c0) = a0.sin_cos();
                    let (s1, c1) = a1.sin_cos();
                    let p0 = cap_center + (plane_axis * c0 + outward * s0) * r;
                    let p1 = cap_center + (plane_axis * c1 + outward * s1) * r;
                    vertices.push(LineVertexData::new(p0, color));
                    vertices.push(LineVertexData::new(p1, color));
                }
            }
        }

        LineSegments::from_colored_vertices(vertices).with_name("tube_area_light_helper")
    }

    /// Builds a spotlight cone frustum wireframe from `light.position` along `light.direction`
    /// out to `light.range`, including outer and inner penumbra end circles.
    pub fn spot(light: &SpotLight) -> LineSegments {
        let outer_color = normalize_light_rgba(light.color, 1.0);
        let inner_color = normalize_light_rgba(light.color, 0.55);
        let range = light.range.abs().max(0.05);
        let outer_angle = light.outer_angle.clamp(0.01, FRAC_PI_2 - 0.01);
        let inner_angle = light.inner_angle.clamp(0.0, outer_angle);
        let (right, up, forward) = orthonormal_basis(light.direction);

        let apex = light.position;
        let end_center = apex + forward * range;
        let r_outer = range * outer_angle.tan();
        let mid_center = apex + forward * (range * 0.5);

        let mut vertices = Vec::with_capacity(180);
        // Central beam axis.
        vertices.push(LineVertexData::new(apex, outer_color));
        vertices.push(LineVertexData::new(end_center, outer_color));

        // 8 cone frustum generator rays around the outer cone perimeter.
        for i in 0..8_u32 {
            let theta = (i as f32 / 8.0) * TAU;
            let (s, c) = theta.sin_cos();
            let rim = end_center + (right * c + up * s) * r_outer;
            vertices.push(LineVertexData::new(apex, outer_color));
            vertices.push(LineVertexData::new(rim, outer_color));
        }

        // Outer end circle + mid-cone cross-section circle.
        push_circle(
            end_center,
            right,
            up,
            r_outer,
            32,
            outer_color,
            &mut vertices,
        );
        push_circle(
            mid_center,
            right,
            up,
            r_outer * 0.5,
            24,
            inner_color,
            &mut vertices,
        );

        // Inner full-brightness cone circle if distinct from zero.
        if inner_angle > 1e-3 {
            let r_inner = range * inner_angle.tan();
            push_circle(
                end_center,
                right,
                up,
                r_inner,
                24,
                inner_color,
                &mut vertices,
            );
        }

        LineSegments::from_colored_vertices(vertices).with_name("spot_light_helper")
    }

    /// Builds an omnidirectional point-light wireframe consisting of 3 orthogonal attenuation-range
    /// great circles and a 3D center star at `light.position`.
    pub fn point(light: &PointLight) -> LineSegments {
        let color = normalize_light_rgba(light.color, 1.0);
        let pos = light.position;
        let range = light.range.abs().max(0.05);
        let star_r = (range * 0.12).clamp(0.04, 0.35);

        let mut vertices = Vec::with_capacity(240);
        // 3 orthogonal range circles (XY, XZ, YZ).
        push_circle(pos, Vec3::X, Vec3::Y, range, 32, color, &mut vertices);
        push_circle(pos, Vec3::X, Vec3::Z, range, 32, color, &mut vertices);
        push_circle(pos, Vec3::Y, Vec3::Z, range, 32, color, &mut vertices);

        // Center star (3 principal axes + 4 body diagonals).
        let diag = star_r * 0.707_106_77;
        for axis in [
            Vec3::X * star_r,
            Vec3::Y * star_r,
            Vec3::Z * star_r,
            Vec3::new(diag, diag, diag),
            Vec3::new(-diag, diag, diag),
            Vec3::new(diag, -diag, diag),
            Vec3::new(diag, diag, -diag),
        ] {
            vertices.push(LineVertexData::new(pos - axis, color));
            vertices.push(LineVertexData::new(pos + axis, color));
        }

        LineSegments::from_colored_vertices(vertices).with_name("point_light_helper")
    }
}

/// Bounding Volume Hierarchy debug wireframe visualizer (`THREE.MeshBVHHelper` analogue).
#[derive(Clone, Copy, Debug)]
pub struct BvhHelper;

impl BvhHelper {
    /// Emits 12-edge bounding boxes for every node in `mesh.bvh()` up to `max_depth` (`0` = root
    /// node only), transformed into world space by `world`.
    pub fn from_mesh(
        mesh: &MeshData,
        world: Mat4,
        max_depth: u32,
        hex_srgb: u32,
        opacity: f32,
    ) -> LineSegments {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        let color = [r, g, b, opacity.clamp(0.0, 1.0)];
        let level_boxes = mesh.bvh().level_aabbs(max_depth);
        let mut vertices = Vec::with_capacity(level_boxes.len() * 24);
        for (_depth, local_aabb) in level_boxes {
            let local_corners = aabb_corners(local_aabb);
            let world_corners = local_corners.map(|c| world.transform_point3(c));
            push_box_corners(&world_corners, color, &mut vertices);
        }
        LineSegments::from_colored_vertices(vertices).with_name("bvh_helper")
    }
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;
    use crate::geometry::{BoxGeometry, SphereGeometry, TorusGeometry, Vertex};
    use crate::material::StandardMaterial;
    use crate::scene::Transform;
    use crate::skin::{Skeleton, SkinnedMesh};
    use crate::world::Mesh;

    #[test]
    fn box_skeleton_light_and_bvh_helpers_emit_non_empty_even_line_segments() {
        let mut scene = Scene::new();
        let mesh_node = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.0, 4.0, 6.0),
                StandardMaterial::obsidian(),
            )
            .with_xyz(3.0, -1.0, 2.0),
        );

        // 1. BoxHelper::from_aabb and BoxHelper::for_node
        let box_lines = BoxHelper::for_node(&scene, mesh_node, 0xffd86b).expect("box helper");
        assert_eq!(box_lines.vertices.len(), 24);
        assert_eq!(box_lines.vertices.len() % 2, 0);
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for v in &box_lines.vertices {
            min_p = min_p.min(v.pos);
            max_p = max_p.max(v.pos);
        }
        assert!(min_p.distance(Vec3::new(2.0, -3.0, -1.0)) < 1e-5);
        assert!(max_p.distance(Vec3::new(4.0, 1.0, 5.0)) < 1e-5);

        // 2. SkeletonHelper::for_skinned_node
        let root_bone = scene.add_group("pelvis", Transform::from_xyz(0.0, 1.0, 0.0));
        let spine_bone = scene.add_group_to(root_bone, "spine", Transform::from_xyz(0.0, 0.8, 0.0));
        let head_bone = scene.add_group_to(spine_bone, "head", Transform::from_xyz(0.0, 0.6, 0.0));
        let bind_worlds = scene.graph().world_matrices();
        let skeleton = Skeleton::from_bind_world_matrices(
            vec![root_bone, spine_bone, head_bone],
            &bind_worlds,
        );
        let skin_geom = MeshData::new(
            vec![
                Vertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
                Vertex::new([0.2, 1.8, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
                Vertex::new([0.0, 2.4, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0]),
            ],
            vec![0, 1, 2],
        );
        let skinned_node = scene.add_skinned_mesh(SkinnedMesh::new(
            skin_geom,
            vec![[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]],
            vec![
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            skeleton,
            StandardMaterial::gold(),
        ));
        let skel_lines = SkeletonHelper::for_skinned_node(&scene, skinned_node, 0x38d996, 0xffd86b)
            .expect("skeleton helper");
        // 2 bone links (4 verts) + 3 joints * 3 crosshair axes * 2 verts (18 verts) = 22 verts.
        assert_eq!(skel_lines.vertices.len(), 22);
        assert_eq!(skel_lines.vertices.len() % 2, 0);

        // BoxHelper::for_node also works on SkinnedMesh nodes!
        let skin_box =
            BoxHelper::for_node(&scene, skinned_node, 0x4da3ff).expect("skinned box helper");
        assert_eq!(skin_box.vertices.len(), 24);

        // 3. LightHelper (directional, spot, point)
        let dir_helper = LightHelper::directional(
            Vec3::new(0.0, 4.0, 0.0),
            &DirectionalLight::new(Vec3::new(-0.3, 0.8, 0.5), 1.5),
            1.2,
        );
        assert!(!dir_helper.vertices.is_empty());
        assert_eq!(dir_helper.vertices.len() % 2, 0);

        let spot_helper = LightHelper::spot(&SpotLight::look_at(
            Vec3::new(0.0, 5.0, 2.0),
            Vec3::ZERO,
            0xffaa44,
            3.0,
            10.0,
            0.45,
        ));
        assert!(!spot_helper.vertices.is_empty());
        assert_eq!(spot_helper.vertices.len() % 2, 0);

        let point_helper = LightHelper::point(&PointLight::new(
            Vec3::new(1.0, 2.0, -1.0),
            0x44ccff,
            2.5,
            6.0,
        ));
        assert!(!point_helper.vertices.is_empty());
        assert_eq!(point_helper.vertices.len() % 2, 0);

        // 4. BvhHelper::from_mesh
        let torus = TorusGeometry::new(1.5, 0.4, 16, 32).to_mesh_data();
        let world = Mat4::from_rotation_translation(Quat::from_rotation_x(0.4), Vec3::Y);
        let root_only = BvhHelper::from_mesh(&torus, world, 0, 0x38d996, 0.8);
        let depth_3 = BvhHelper::from_mesh(&torus, world, 3, 0x38d996, 0.6);
        assert_eq!(root_only.vertices.len(), 24);
        assert!(depth_3.vertices.len() > root_only.vertices.len());
        assert_eq!(depth_3.vertices.len() % 2, 0);
        let _ = SphereGeometry::new(1.0, 12);
    }

    #[test]
    fn rect_area_helper_outlines_the_panel_and_points_along_its_beam() {
        let light = RectAreaLight::look_at(
            Vec3::new(0.0, 3.0, 4.0),
            Vec3::ZERO,
            0xfff1dc,
            4.0,
            2.0,
            1.0,
        );
        let helper = LightHelper::rect_area(&light);
        assert_eq!(helper.vertices.len() % 2, 0);
        // The outline comes first and visits every corner of the panel.
        for (segment, corner) in helper.vertices.chunks(2).zip(light.corners()) {
            assert!((segment[0].pos - corner).length() < 1e-5);
        }
        // The arrow leaves the centre along the direction the panel shines.
        let arrow = &helper.vertices[12..14];
        assert!((arrow[0].pos - light.position).length() < 1e-5);
        let along = (arrow[1].pos - arrow[0].pos).normalize();
        assert!((along - light.direction()).length() < 1e-5);

        let disc = DiscAreaLight::look_at(Vec3::new(0.0, 2.5, 1.5), Vec3::ZERO, 0xffe8c0, 5.0, 0.8)
            .with_two_sided(true);
        let disc_helper = LightHelper::disc_area(&disc);
        assert!(!disc_helper.vertices.is_empty());
        assert_eq!(disc_helper.vertices.len() % 2, 0);

        let tube = TubeAreaLight::from_endpoints(
            Vec3::new(-1.5, 2.0, 0.0),
            Vec3::new(1.5, 2.0, 0.0),
            0x48d8ff,
            6.0,
            0.08,
        );
        let tube_helper = LightHelper::tube_area(&tube);
        assert!(!tube_helper.vertices.is_empty());
        assert_eq!(tube_helper.vertices.len() % 2, 0);
    }
}
