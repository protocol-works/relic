//! Architectural gallery geometry, memoized procedural PBR textures, and glowing reverb-zone
//! wireframe builders for [`super::SpatialAudioGallery`].

use std::f32::consts::FRAC_PI_2;
use std::sync::OnceLock;

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    Aabb, AmbientLight, BoxGeometry, ConeGeometry, CylinderGeometry, DirectionalLight, Fog, Group,
    HemisphereLight, LineSegments, LineVertexData, Mesh, NodeId, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry, Transform,
};

pub(super) const BACKGROUND_HEX: u32 = 0x090d16;

/// World-space bounds of the left-wing `Cathedral` reverb zone.
pub(super) fn cathedral_zone_aabb() -> Aabb {
    Aabb::new(Vec3::new(-5.65, 0.06, -4.50), Vec3::new(-0.42, 3.70, 3.15))
}

/// World-space bounds of the right-wing `Tunnel` reverb zone.
pub(super) fn tunnel_zone_aabb() -> Aabb {
    Aabb::new(Vec3::new(0.42, 0.06, -4.50), Vec3::new(5.65, 3.35, 3.15))
}

struct GalleryTextures {
    stone_albedo: Texture2D,
    stone_normal: Texture2D,
    baffle_albedo: Texture2D,
}

fn gallery_textures() -> &'static GalleryTextures {
    static TEX: OnceLock<GalleryTextures> = OnceLock::new();
    TEX.get_or_init(|| {
        let size = 128_u32;
        let mut stone_rgba = vec![0_u8; (size * size * 4) as usize];
        for y in 0..size {
            for x in 0..size {
                let gx = x % 32;
                let gy = y % 32;
                let grout = gx == 0 || gy == 0 || gx == 31 || gy == 31;
                let tile_id = ((x / 32) * 7 + (y / 32) * 13) as i32;
                let grain = (hash(x as i32, y as i32) - 0.5) * 14.0;
                let tile_tint = (hash(tile_id, 3) - 0.5) * 10.0;
                let base = if grout {
                    20.0
                } else {
                    44.0 + grain + tile_tint
                };
                let idx = ((y * size + x) * 4) as usize;
                stone_rgba[idx] = (base * 0.96).clamp(8.0, 96.0) as u8;
                stone_rgba[idx + 1] = (base * 1.02).clamp(8.0, 102.0) as u8;
                stone_rgba[idx + 2] = (base * 1.16).clamp(10.0, 118.0) as u8;
                stone_rgba[idx + 3] = 255;
            }
        }

        let mut baffle_rgba = vec![0_u8; (size * size * 4) as usize];
        for y in 0..size {
            for x in 0..size {
                let slat = x % 16;
                let groove = slat < 3;
                let wood_grain = (hash((x / 2) as i32, (y / 8) as i32) - 0.5) * 18.0;
                let idx = ((y * size + x) * 4) as usize;
                if groove {
                    baffle_rgba[idx] = 22;
                    baffle_rgba[idx + 1] = 18;
                    baffle_rgba[idx + 2] = 16;
                } else {
                    baffle_rgba[idx] = (108.0 + wood_grain).clamp(40.0, 165.0) as u8;
                    baffle_rgba[idx + 1] = (72.0 + wood_grain * 0.7).clamp(28.0, 120.0) as u8;
                    baffle_rgba[idx + 2] = (46.0 + wood_grain * 0.5).clamp(18.0, 90.0) as u8;
                }
                baffle_rgba[idx + 3] = 255;
            }
        }

        GalleryTextures {
            stone_albedo: Texture2D::from_rgba8(size, size, stone_rgba),
            stone_normal: Texture2D::normal_wave(64, 4.0, 0.35),
            baffle_albedo: Texture2D::from_rgba8(size, size, baffle_rgba),
        }
    })
}

pub(super) struct BuiltStage {
    pub(super) scene: Scene,
    pub(super) baffle_group: Group,
    #[cfg(not(feature = "audio"))]
    pub(super) baffle_core_node: NodeId,
    pub(super) listener_group: Group,
    pub(super) listener_head_node: NodeId,
    pub(super) vu_left_node: NodeId,
    pub(super) vu_right_node: NodeId,
    pub(super) cathedral_wire_node: NodeId,
    pub(super) tunnel_wire_node: NodeId,
    pub(super) rays_node: NodeId,
}

/// Builds the resonant architectural gallery, movable acoustic baffle wall, glowing reverb zone
/// wireframe volumes (`Cathedral` & `Tunnel`), and binaural listener stand.
pub(super) fn build_gallery_stage(initial_wall_x: f32, initial_listener_x: f32) -> BuiltStage {
    let tex = gallery_textures();
    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_ambient_light(AmbientLight::new(0x283450, 0.34))
        .with_hemisphere_light(HemisphereLight::new(0x8cb4ff, 0x241a14, 0.46))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.48, 0.82, 0.44), 1.65)
                .with_color_hex(0xfff0dc)
                .with_cast_shadow(true),
        )
        .with_fog(Fog::new(BACKGROUND_HEX, 16.0, 42.0));

    // Warm golden glow inside the left Cathedral zone, cool cyan glow inside the right Tunnel zone,
    // and subtle neutral fill over the listener rig.
    scene.add_point_light(PointLight::new(
        Vec3::new(-3.1, 2.5, -0.8),
        0xffb844,
        3.2,
        11.0,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(3.1, 2.4, -0.8),
        0x28dcff,
        3.0,
        11.0,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 3.4, 2.6),
        0xd8e4ff,
        1.8,
        10.0,
    ));

    let t_stone = scene.add_texture(tex.stone_albedo.clone());
    let t_stone_n = scene.add_texture(tex.stone_normal.clone());
    let t_baffle = scene.add_texture(tex.baffle_albedo.clone());

    let floor_mat = StandardMaterial::from_hex(0xcfd8e6)
        .with_albedo_map(t_stone)
        .with_normal_map(t_stone_n)
        .with_uv_scale(7.0, 5.0)
        .with_metallic(0.12)
        .with_roughness(0.36);
    let basalt_mat = StandardMaterial::from_hex(0x1b212e)
        .with_normal_map(t_stone_n)
        .with_uv_scale(3.0, 3.0)
        .with_metallic(0.18)
        .with_roughness(0.54);
    let brass_mat = StandardMaterial::from_hex(0xdca64a)
        .with_metallic(0.90)
        .with_roughness(0.24);
    let baffle_wood = StandardMaterial::from_hex(0xe8d5c0)
        .with_albedo_map(t_baffle)
        .with_uv_scale(3.5, 2.0)
        .with_metallic(0.06)
        .with_roughness(0.62);

    // Gallery floor slab (pickable = false so horizontal rays never graze the floor).
    scene.add(
        Mesh::new(BoxGeometry::new(26.0, 0.24, 18.0), floor_mat)
            .with_name("GalleryFloor")
            .with_xyz(0.0, -0.12, -0.6)
            .with_pickable(false),
    );

    // Inlaid brass acoustic compass rings on the gallery floor.
    for (idx, radius) in [2.2_f32, 4.4].into_iter().enumerate() {
        scene.add(
            Mesh::new(TorusGeometry::new(radius, 0.022, 8, 56), brass_mat)
                .with_name(format!("AcousticFloorRing{idx}"))
                .with_xyz(0.0, 0.015, -0.7)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                .with_pickable(false),
        );
    }

    // Flanking architectural colonnade pillars and lintel beams framing the two reverb wings.
    for side in [-1.0_f32, 1.0] {
        let col_x = side * 6.35;
        for i in 0..4 {
            let col_z = -4.2 + i as f32 * 2.45;
            scene.add(
                Mesh::new(CylinderGeometry::new(0.26, 0.31, 4.4, 16), basalt_mat)
                    .with_name(format!("GalleryColumn_{side}_{i}"))
                    .with_xyz(col_x, 2.2, col_z)
                    .with_pickable(false),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(0.76, 0.18, 0.76), basalt_mat)
                    .with_name(format!("ColumnPlinth_{side}_{i}"))
                    .with_xyz(col_x, 0.09, col_z)
                    .with_pickable(false),
            );
            scene.add(
                Mesh::new(TorusGeometry::new(0.30, 0.032, 8, 20), brass_mat)
                    .with_name(format!("ColumnRing_{side}_{i}"))
                    .with_xyz(col_x, 4.1, col_z)
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                    .with_pickable(false),
            );
        }
        scene.add(
            Mesh::new(BoxGeometry::new(0.48, 0.34, 8.4), basalt_mat)
                .with_name(format!("GalleryLintel_{side}"))
                .with_xyz(col_x, 4.55, -0.52)
                .with_pickable(false),
        );
    }

    // Rear architectural backdrop colonnade arch-wall behind the emitter orbit.
    for i in 0..5 {
        let x = -4.8 + i as f32 * 2.4;
        scene.add(
            Mesh::new(BoxGeometry::new(0.55, 4.2, 0.42), basalt_mat)
                .with_name(format!("RearPilaster{i}"))
                .with_xyz(x, 2.1, -5.55)
                .with_pickable(false),
        );
    }
    scene.add(
        Mesh::new(BoxGeometry::new(13.4, 0.38, 0.52), basalt_mat)
            .with_name("RearCornice")
            .with_xyz(0.0, 4.38, -5.55)
            .with_pickable(false),
    );

    // Subtle floor pads marking the Cathedral (left, warm gold) and Tunnel (right, cool cyan) zones.
    let cath_aabb = cathedral_zone_aabb();
    let tun_aabb = tunnel_zone_aabb();
    let cath_pad_mat = StandardMaterial::from_hex(0x6b4b1e)
        .with_emissive(0.28)
        .with_roughness(0.42);
    let tun_pad_mat = StandardMaterial::from_hex(0x184c66)
        .with_emissive(0.28)
        .with_roughness(0.42);
    scene.add(
        Mesh::new(
            BoxGeometry::new(cath_aabb.size().x, 0.03, cath_aabb.size().z),
            cath_pad_mat,
        )
        .with_name("CathedralFloorPad")
        .with_xyz(cath_aabb.center().x, 0.015, cath_aabb.center().z)
        .with_pickable(false),
    );
    scene.add(
        Mesh::new(
            BoxGeometry::new(tun_aabb.size().x, 0.03, tun_aabb.size().z),
            tun_pad_mat,
        )
        .with_name("TunnelFloorPad")
        .with_xyz(tun_aabb.center().x, 0.015, tun_aabb.center().z)
        .with_pickable(false),
    );

    // Glowing Reverb Zone wireframe boxes (`Cathedral` & `Tunnel`).
    let cathedral_wire_node = scene.add_lines(build_reverb_zone_wireframe(
        "CathedralZoneWire",
        cath_aabb,
        0xffbe44,
        2.4,
        2.2,
    ));
    let tunnel_wire_node = scene.add_lines(build_reverb_zone_wireframe(
        "TunnelZoneWire",
        tun_aabb,
        0x26dcff,
        2.1,
        1.7,
    ));

    // Central Movable Acoustic Baffle Wall (`pickable = true` on `baffle_core_node` so BVH rays
    // intersect the exact wall slab!).
    let baffle_group = scene.add_group(
        "AcousticBaffleGroup",
        Transform::from_xyz(initial_wall_x, 0.0, 0.15),
    );
    let baffle_core_node = scene.add_mesh_to(
        baffle_group,
        Mesh::new(BoxGeometry::new(4.10, 2.75, 0.36), baffle_wood)
            .with_name("AcousticBaffleWall")
            .with_xyz(0.0, 1.48, 0.0)
            .with_pickable(true),
    );
    #[cfg(feature = "audio")]
    let _ = baffle_core_node;
    // Basalt base plinth & bronze perimeter frame on the baffle wall.
    scene.add_mesh_to(
        baffle_group,
        Mesh::new(BoxGeometry::new(4.36, 0.22, 0.62), basalt_mat)
            .with_name("BaffleBasePlinth")
            .with_xyz(0.0, 0.11, 0.0)
            .with_pickable(false),
    );
    scene.add_mesh_to(
        baffle_group,
        Mesh::new(BoxGeometry::new(4.22, 0.10, 0.44), brass_mat)
            .with_name("BaffleTopRail")
            .with_xyz(0.0, 2.88, 0.0)
            .with_pickable(false),
    );
    for side in [-1.0_f32, 1.0] {
        scene.add_mesh_to(
            baffle_group,
            Mesh::new(BoxGeometry::new(0.10, 2.78, 0.44), brass_mat)
                .with_name(format!("BaffleSidePost_{side}"))
                .with_xyz(side * 2.06, 1.48, 0.0)
                .with_pickable(false),
        );
    }

    // Sculpted Binaural Listener Rig + flanking live L / R Stereo VU Meter bars.
    let listener_group = scene.add_group(
        "BinauralListenerGroup",
        Transform::from_xyz(initial_listener_x, 0.0, 2.65),
    );
    scene.add_mesh_to(
        listener_group,
        Mesh::new(CylinderGeometry::new(0.42, 0.52, 0.12, 24), basalt_mat)
            .with_name("ListenerBase")
            .with_xyz(0.0, 0.06, 0.0)
            .with_pickable(false),
    );
    scene.add_mesh_to(
        listener_group,
        Mesh::new(CylinderGeometry::new(0.055, 0.075, 1.12, 16), brass_mat)
            .with_name("ListenerMast")
            .with_xyz(0.0, 0.64, 0.0)
            .with_pickable(false),
    );
    let head_mat = StandardMaterial::from_hex(0x202736)
        .with_metallic(0.45)
        .with_roughness(0.24);
    let listener_head_node = scene.add_mesh_to(
        listener_group,
        Mesh::new(SphereGeometry::new(0.22, 24), head_mat)
            .with_name("ListenerHead")
            .with_xyz(0.0, 1.32, 0.0)
            .with_pickable(false),
    );
    #[cfg(not(feature = "audio"))]
    let _ = listener_head_node;
    for (ear_name, sx) in [("LeftEar", -0.23_f32), ("RightEar", 0.23)] {
        scene.add_mesh_to(
            listener_group,
            Mesh::new(CylinderGeometry::new(0.065, 0.065, 0.06, 16), brass_mat)
                .with_name(ear_name)
                .with_xyz(sx, 1.32, 0.0)
                .with_rotation(Quat::from_rotation_z(FRAC_PI_2))
                .with_pickable(false),
        );
    }
    // Forward (-Z) gaze indicator cone on the listener head.
    scene.add_mesh_to(
        listener_group,
        Mesh::new(ConeGeometry::new(0.065, 0.18, 16), brass_mat)
            .with_name("ListenerNoseCone")
            .with_xyz(0.0, 1.32, -0.26)
            .with_rotation(Quat::from_rotation_x(-FRAC_PI_2))
            .with_pickable(false),
    );

    let vu_l_mat = StandardMaterial::from_hex(0x36f596)
        .with_emissive(1.8)
        .with_roughness(0.25);
    let vu_r_mat = StandardMaterial::from_hex(0x38d6ff)
        .with_emissive(1.8)
        .with_roughness(0.25);
    let vu_left_node = scene.add_mesh_to(
        listener_group,
        Mesh::new(BoxGeometry::new(0.11, 1.0, 0.11), vu_l_mat)
            .with_name("ListenerVuLeft")
            .with_xyz(-0.48, 0.55, 0.0)
            .with_pickable(false),
    );
    let vu_right_node = scene.add_mesh_to(
        listener_group,
        Mesh::new(BoxGeometry::new(0.11, 1.0, 0.11), vu_r_mat)
            .with_name("ListenerVuRight")
            .with_xyz(0.48, 0.55, 0.0)
            .with_pickable(false),
    );

    // Live Green / Red Occlusion Raycast LineSegments container.
    let ray_lines = style_wide_lines(
        LineSegments::from_colored_vertices(Vec::new())
            .with_name("AcousticOcclusionRays")
            .additive(),
        2.8,
        2.4,
    );
    let rays_node = scene.add_lines(ray_lines);

    BuiltStage {
        scene,
        baffle_group,
        #[cfg(not(feature = "audio"))]
        baffle_core_node,
        listener_group,
        listener_head_node,
        vu_left_node,
        vu_right_node,
        cathedral_wire_node,
        tunnel_wire_node,
        rays_node,
    }
}

/// Builds a 12-edge glowing AABB wireframe box.
pub(super) fn build_reverb_zone_wireframe(
    name: &str,
    aabb: Aabb,
    hex_srgb: u32,
    width_px: f32,
    emissive: f32,
) -> LineSegments {
    let mut verts = Vec::with_capacity(24);
    write_reverb_zone_vertices(&mut verts, aabb, hex_srgb, 0.92);
    style_wide_lines(
        LineSegments::from_colored_vertices(verts)
            .with_name(name)
            .additive(),
        width_px,
        emissive,
    )
}

fn style_wide_lines(lines: LineSegments, width_px: f32, emissive: f32) -> LineSegments {
    #[cfg(feature = "wide-lines")]
    {
        lines.with_width_px(width_px).with_emissive(emissive)
    }
    #[cfg(not(feature = "wide-lines"))]
    {
        let _ = (width_px, emissive);
        lines
    }
}

pub(super) fn write_reverb_zone_vertices(
    dst: &mut Vec<LineVertexData>,
    aabb: Aabb,
    hex_srgb: u32,
    opacity: f32,
) {
    let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
    let main_col = [r, g, b, opacity.clamp(0.0, 1.0)];
    let dim_col = [
        r * 0.55,
        g * 0.55,
        b * 0.55,
        (opacity * 0.65).clamp(0.0, 1.0),
    ];
    let (mn, mx) = (aabb.min, aabb.max);

    let c000 = Vec3::new(mn.x, mn.y, mn.z);
    let c100 = Vec3::new(mx.x, mn.y, mn.z);
    let c010 = Vec3::new(mn.x, mx.y, mn.z);
    let c110 = Vec3::new(mx.x, mx.y, mn.z);
    let c001 = Vec3::new(mn.x, mn.y, mx.z);
    let c101 = Vec3::new(mx.x, mn.y, mx.z);
    let c011 = Vec3::new(mn.x, mx.y, mx.z);
    let c111 = Vec3::new(mx.x, mx.y, mx.z);

    dst.clear();
    let edges = [
        // Bottom perimeter
        (c000, c100, main_col),
        (c100, c101, main_col),
        (c101, c001, main_col),
        (c001, c000, main_col),
        // Top perimeter
        (c010, c110, main_col),
        (c110, c111, main_col),
        (c111, c011, main_col),
        (c011, c010, main_col),
        // Vertical pillars
        (c000, c010, dim_col),
        (c100, c110, dim_col),
        (c101, c111, dim_col),
        (c001, c011, dim_col),
    ];
    for (a, b_pt, col) in edges {
        dst.push(LineVertexData::new(a, col));
        dst.push(LineVertexData::new(b_pt, col));
    }
}
