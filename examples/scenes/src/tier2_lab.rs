//! Unified `Tier2Lab` (Scene 4) composition showcasing Relic's Tier 2 capabilities:
//!
//! * **Animated glTF 2.0 / `.glb` Articulated Kinetic Arm** synthesized with [`GlbBuilder`],
//!   parsed via [`parse_glb`], and instantiated via
//!   [`relic_core::GltfAsset::instantiate_animated_into`] into [`Scene`] + [`AnimationMixer`]
//!   (4-bone [`relic_core::SkinnedMesh`] + bind-space [`MorphTarget`] + live `Sweep` ↔ `Pulse`
//!   [`AnimationMixer::crossfade`]), casting live animated PCF shadows.
//! * **Architectural Multi-Step SSAO Plinth** with crisp 90° concave risers and buttress alcoves
//!   highlighting depth-reconstructed **SSAO** contact occlusion and live shadow receiving.
//! * **Imported Wavefront `.obj` + `.mtl` Faceted Crystal Artifact** ([`parse_obj_with_mtl`]).
//! * **Morph-Target Breathing Sculpture** driven by [`KeyframeTrack::morph_weights`].
//! * **HDR Emissive Neon Rings & Solar Core** (`emissive >= 3.5`) for **HDR Bloom**, **ACES vs
//!   AgX** highlight desaturation, and **Exposure** (`0.25..=2.50`) authoring.
//! * **3-Tier [`Lod`] Colonnade Pillars** (`64 → 20 → 8` radial segments), an outer sentinel ring
//!   exercising live **camera frustum culling** (`stats.culled_meshes`), and a **6,144-triangle
//!   12-bin SAH [`relic_core::Bvh`] Twisted Torus** for logarithmic triangle picking.

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write as _;

use relic_core::glam::{EulerRot, Mat4, Quat, Vec3};
use relic_core::{
    ActionId, AmbientLight, AnimationClip, AnimationMixer, BoxGeometry, ClipId, CylinderGeometry,
    DirectionalLight, Fog, Geometry, GlbBuilder, Group, HemisphereLight, ImportedAnimation,
    ImportedAnimationChannel, ImportedChannelProperty, ImportedInterpolation, ImportedMorphTarget,
    ImportedNode, ImportedSkin, KeyframeTrack, LineSegments, Lod, Mesh, MeshData, MorphTarget,
    NodeId, PlaneGeometry, PointLight, Ray, Scene, SphereGeometry, SpotLight, StandardMaterial,
    TorusGeometry, Transform, Vertex, parse_glb, parse_obj_with_mtl,
};

use crate::tier1_lab::LabPickInfo;

/// Deep midnight-obsidian studio clear color (`#05060b`) for [`Tier2Lab`].
pub const TIER2_BG_HEX: u32 = 0x05060b;

/// Minimum exposure slider value (`0.25`).
pub const MIN_TIER2_EXPOSURE: f32 = 0.25;
/// Maximum exposure slider value (`2.50`).
pub const MAX_TIER2_EXPOSURE: f32 = 2.50;
/// Default balanced exposure for [`Tier2Lab`] (`1.05`).
pub const DEFAULT_TIER2_EXPOSURE: f32 = 1.05;

/// Names of the two crossfadeable glTF skeletal clips on the kinetic arm.
pub const TIER2_CLIP_NAMES: [&str; 2] = ["Sweep", "Pulse"];

const PLINTH_BASE_Y: f32 = -0.32;

/// Unified Scene 4 (`[4] Tier 2 Lab`) shared 1:1 between `examples/demo` and `examples/rune-embed`.
pub struct Tier2Lab {
    /// Underlying Relic [`Scene`].
    pub scene: Scene,
    /// Deterministic keyframe & crossfade [`AnimationMixer`] driving the GLB rig and morph orb.
    pub mixer: AnimationMixer,
    arm_clips: [ClipId; 2],
    active_clip_idx: usize,
    active_arm_action: ActionId,
    crossfade_count: u32,
    skinned_arm: NodeId,
    crystal_group: Group,
    crystal_nodes: Vec<NodeId>,
    morph_orb: NodeId,
    bvh_knot: NodeId,
    neon_ring_cyan: NodeId,
    neon_ring_solar: NodeId,
    hdr_core: NodeId,
    lod_pillars: Vec<NodeId>,
    outer_sentinels: Vec<NodeId>,
    named_nodes: Vec<(NodeId, &'static str)>,
    hovered: Option<LabPickInfo>,
    hovered_probed: bool,
    last_clicked: Option<LabPickInfo>,
    last_click_probed: bool,
}

impl Default for Tier2Lab {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier2Lab {
    /// Builds the complete `Tier2Lab` scene, parsing its embedded `.glb` kinetic arm and `.obj` +
    /// `.mtl` crystal artifact and advancing to an expressive initial pose.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(TIER2_BG_HEX)
            .with_environment_intensity(0.85)
            .with_box_bevel(0.08)
            .with_ambient_light(AmbientLight::new(0xdbeafe, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0x93c5fd, 0x1e1b2e, 0.34))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.52, 0.92, 0.44), 1.35)
                    .with_color_hex(0xfff4dc)
                    .with_cast_shadow(true)
                    .with_shadow_extent(7.2),
            )
            .with_fog(Fog::new(TIER2_BG_HEX, 20.0, 52.0));

        // Accent shadow-casting spotlight raking across the stepped SSAO plinth & kinetic arm.
        scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(3.8, 5.4, 3.4),
                Vec3::new(-0.2, 0.6, 0.0),
                0x7dd3fc,
                5.5,
                16.0,
                0.58,
            )
            .with_cast_shadow(true),
        );
        // Warm & cool fill point lights around the artifacts.
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.6, 2.2, 1.8),
            0x38bdf8,
            2.6,
            8.5,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(2.3, 2.0, 1.9),
            0xff7a3d,
            2.4,
            8.0,
        ));

        let mut named_nodes: Vec<(NodeId, &'static str)> = Vec::new();

        // 1. Dark studio floor + subtle reference grid + multi-step architectural SSAO plinth.
        let floor = scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(46.0, 46.0),
                StandardMaterial::dielectric_hex(0x121521, 0.86).with_metallic(0.12),
            )
            .with_xyz(0.0, PLINTH_BASE_Y, 0.0)
            .with_cast_shadow(false),
        );
        named_nodes.push((floor, "Studio Floor"));

        scene.add_lines(LineSegments::grid(22.0, 22, 0x283248, 0.34).with_xyz(
            0.0,
            PLINTH_BASE_Y + 0.004,
            0.0,
        ));

        let stone_outer = StandardMaterial::dielectric_hex(0x9aa5b8, 0.76).with_rim(0.15);
        let stone_mid = StandardMaterial::dielectric_hex(0xb4bfd2, 0.70).with_rim(0.18);
        let stone_top = StandardMaterial::dielectric_hex(0xcbd5e1, 0.64).with_rim(0.20);
        let obsidian_trim = StandardMaterial::metal_hex(0x1e2433, 0.28);

        // Three concentric 90-degree stepped risers + radial corner buttresses -> strong SSAO creases!
        for (w, h, d, y, mat) in [
            (6.4, 0.22, 5.4, PLINTH_BASE_Y + 0.11, stone_outer),
            (4.7, 0.22, 4.0, PLINTH_BASE_Y + 0.33, stone_mid),
            (3.1, 0.22, 2.7, PLINTH_BASE_Y + 0.55, stone_top),
            (1.45, 0.16, 1.45, PLINTH_BASE_Y + 0.74, obsidian_trim),
        ] {
            let step_id =
                scene.add_mesh(Mesh::new(BoxGeometry::new(w, h, d), mat).with_xyz(0.0, y, 0.0));
            named_nodes.push((step_id, "SSAO Stepped Plinth"));
        }

        // Architectural 90° L-alcove ribs framing the plinth steps for extra SSAO contact depth.
        for sx in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                let rib = scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.46, 0.44, 0.46), stone_mid).with_xyz(
                        sx * 1.62,
                        PLINTH_BASE_Y + 0.44,
                        sz * 1.40,
                    ),
                );
                named_nodes.push((rib, "SSAO Corner Buttress"));
            }
        }

        // HDR emissive trim bars recessed along the front plinth riser (`emissive = 3.6`).
        let neon_trim_mat = StandardMaterial::emissive_hex(0x38bdf8, 3.6);
        for sx in [-1.05_f32, 1.05] {
            let strip = scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.15, 0.045, 0.06), neon_trim_mat)
                    .with_xyz(sx, PLINTH_BASE_Y + 0.45, 2.02)
                    .with_cast_shadow(false),
            );
            named_nodes.push((strip, "HDR Plinth Trim"));
        }

        // 2. Animated glTF / GLB 4-Bone Articulated Kinetic Arm built via `GlbBuilder` -> `parse_glb`
        //    -> `instantiate_animated_into(&mut scene, &mut mixer)`.
        let mut mixer = AnimationMixer::new();
        let arm_glb = build_kinetic_arm_glb();
        let arm_asset = parse_glb(&arm_glb).unwrap_or_default();
        let arm_inst = arm_asset.instantiate_animated_into(&mut scene, &mut mixer);
        let skinned_arm = arm_inst
            .skinned_nodes
            .first()
            .copied()
            .unwrap_or_else(|| scene.add_group("fallback_arm", Transform::IDENTITY));
        named_nodes.push((skinned_arm, "GLB Kinetic Arm"));

        let clip_sweep = arm_inst
            .clips
            .first()
            .copied()
            .unwrap_or_else(|| mixer.add_clip(AnimationClip::new("Sweep", Vec::new())));
        let clip_pulse = arm_inst
            .clips
            .get(1)
            .copied()
            .unwrap_or_else(|| mixer.add_clip(AnimationClip::new("Pulse", Vec::new())));
        let active_arm_action = mixer.play(clip_sweep);

        // 3. Imported Wavefront OBJ + MTL Faceted Crystal Artifact on left stepped pedestal.
        let left_ped = scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.05, 0.56, 1.05), stone_mid).with_xyz(
                -2.32,
                PLINTH_BASE_Y + 0.50,
                0.58,
            ),
        );
        named_nodes.push((left_ped, "Crystal Pedestal"));

        let crystal_group = scene.add_group(
            "obj_crystal_artifact",
            Transform::from_xyz(-2.32, PLINTH_BASE_Y + 1.38, 0.58),
        );
        let (obj_src, mtl_src) = synthesize_crystal_obj_and_mtl();
        let crystal_nodes = match parse_obj_with_mtl(&obj_src, &mtl_src) {
            Ok(obj_asset) => obj_asset.instantiate_under(&mut scene, crystal_group),
            Err(_) => Vec::new(),
        };
        for (i, &cn) in crystal_nodes.iter().enumerate() {
            let label = if i == 0 {
                "OBJ Crystal Gem"
            } else {
                "OBJ Gold Setting"
            };
            named_nodes.push((cn, label));
        }

        // 4. Morph-Target Breathing Sculpture on right-front stepped pedestal (kept left of x = +2.3
        //    so Rune's right-hand HUD card never overlaps it!).
        let right_ped = scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.0, 0.50, 1.0), stone_mid).with_xyz(
                1.82,
                PLINTH_BASE_Y + 0.47,
                0.78,
            ),
        );
        named_nodes.push((right_ped, "Morph Pedestal"));

        let (orb_geom, orb_targets) = build_morph_breathing_orb();
        let morph_orb = scene.add_mesh(
            Mesh::new(
                orb_geom,
                StandardMaterial::metal_hex(0xf4976c, 0.18).with_rim(0.45),
            )
            .with_name("morph_breathing_orb")
            .with_morph_targets(orb_targets, vec![0.0, 0.0])
            .with_xyz(1.82, PLINTH_BASE_Y + 1.32, 0.78),
        );
        named_nodes.push((morph_orb, "Morph Breathing Orb"));

        let morph_clip = mixer.add_clip(AnimationClip::new(
            "OrbBreathe",
            vec![KeyframeTrack::morph_weights(
                morph_orb,
                vec![0.0, 1.1, 2.2, 3.3],
                2,
                vec![
                    0.15, 0.05, // t = 0.0
                    0.95, 0.25, // t = 1.1
                    0.30, 0.90, // t = 2.2
                    0.15, 0.05, // t = 3.3
                ],
            )],
        ));
        let _ = mixer.play(morph_clip);

        // 5. High-Poly 12-bin SAH BVH Twisted Fluted Torus (`6,144` triangles) on front-left plinth.
        let bvh_mesh_data = build_high_poly_twisted_torus(0.56, 0.19, 48, 64);
        let _ = bvh_mesh_data.bvh();
        let bvh_knot = scene.add_mesh(
            Mesh::new(
                Geometry::custom(bvh_mesh_data),
                StandardMaterial::metal_hex(0x93c5fd, 0.14).with_rim(0.5),
            )
            .with_name("sah_bvh_torus")
            .with_xyz(-1.12, PLINTH_BASE_Y + 1.24, 1.48)
            .with_rotation(Quat::from_euler(EulerRot::YXZ, 0.35, 0.48, 0.15)),
        );
        named_nodes.push((bvh_knot, "SAH BVH Twisted Torus"));

        // 6. HDR Emissive Neon Halo Rings & Blazing Solar Core (`emissive = 3.8..4.8`).
        let neon_ring_cyan = scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(1.55, 0.042, 18, 72),
                StandardMaterial::emissive_hex(0x38bdf8, 4.0),
            )
            .with_name("hdr_neon_cyan")
            .with_xyz(-0.05, 1.72, -0.15)
            .with_cast_shadow(false),
        );
        named_nodes.push((neon_ring_cyan, "HDR Cyan Ring"));

        let neon_ring_solar = scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(1.22, 0.038, 18, 64),
                StandardMaterial::emissive_hex(0xff4d24, 4.4),
            )
            .with_name("hdr_neon_solar")
            .with_xyz(-0.05, 1.72, -0.15)
            .with_cast_shadow(false),
        );
        named_nodes.push((neon_ring_solar, "HDR Solar Ring"));

        let hdr_core = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.20, 28),
                StandardMaterial::emissive_hex(0xffbe3b, 4.8),
            )
            .with_name("hdr_solar_core")
            .with_xyz(-0.05, 2.82, -0.15)
            .with_cast_shadow(false),
        );
        named_nodes.push((hdr_core, "HDR Solar Core"));

        // 7. 3-Tier `Lod` Colonnade Pillars (`64 -> 20 -> 8` segments) around the stage rear arc
        //    + 14 outer perimeter sentinels exercising live camera-frustum culling!
        let pillar_mat = StandardMaterial::metal_hex(0x64748b, 0.34).with_rim(0.28);
        let lod_high = CylinderGeometry::uniform(0.22, 2.55, 64);
        let lod_mid = CylinderGeometry::uniform(0.22, 2.55, 20);
        let lod_low = CylinderGeometry::uniform(0.22, 2.55, 8);

        let mut lod_pillars = Vec::with_capacity(6);
        for i in 0..6 {
            // Arc from -2.65 rad to -0.55 rad in XZ (behind the stage in -Z, spanning X = -4.1..+2.5).
            let frac = i as f32 / 5.0;
            let angle = -2.62 + frac * 1.92;
            let radius = 4.45;
            let x = angle.cos() * radius - 0.35;
            let z = angle.sin() * radius + 0.15;

            let lod_id = scene.add_lod(
                Lod::new(pillar_mat)
                    .with_name(format!("lod_pillar_{i}"))
                    .add_level(0.0, lod_high.clone())
                    .add_level(13.8, lod_mid.clone())
                    .add_level(22.0, lod_low.clone())
                    .with_hysteresis(0.5)
                    .with_xyz(x, PLINTH_BASE_Y + 1.28, z),
            );
            lod_pillars.push(lod_id);
            named_nodes.push((lod_id, "3-Tier LOD Pillar"));

            // Glowing HDR crown ring atop every other colonnade pillar.
            if i % 2 == 0 {
                let crown = scene.add_mesh(
                    Mesh::new(
                        TorusGeometry::new(0.27, 0.032, 12, 28),
                        StandardMaterial::emissive_hex(0x38bdf8, 3.5),
                    )
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                    .with_xyz(x, PLINTH_BASE_Y + 2.58, z)
                    .with_cast_shadow(false),
                );
                named_nodes.push((crown, "HDR Pillar Crown"));
            }
        }

        let sentinel_mat = StandardMaterial::dielectric_hex(0x334155, 0.58).with_metallic(0.4);
        let mut outer_sentinels = Vec::with_capacity(14);
        for i in 0..14 {
            let a = (i as f32 / 14.0) * TAU;
            let r = 19.5;
            let s_id = scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.75, 2.8, 0.75), sentinel_mat)
                    .with_name(format!("outer_sentinel_{i}"))
                    .with_xyz(a.cos() * r, PLINTH_BASE_Y + 1.4, a.sin() * r)
                    .with_cast_shadow(false),
            );
            outer_sentinels.push(s_id);
            named_nodes.push((s_id, "Outer Culling Sentinel"));
        }

        let mut lab = Self {
            scene,
            mixer,
            arm_clips: [clip_sweep, clip_pulse],
            active_clip_idx: 0,
            active_arm_action,
            crossfade_count: 0,
            skinned_arm,
            crystal_group,
            crystal_nodes,
            morph_orb,
            bvh_knot,
            neon_ring_cyan,
            neon_ring_solar,
            hdr_core,
            lod_pillars,
            outer_sentinels,
            named_nodes,
            hovered: None,
            hovered_probed: false,
            last_clicked: None,
            last_click_probed: false,
        };
        // Advance deterministically by 1.15s so the GLB arm, morph orb, and neon rings start in an
        // expressive asymmetric showcase pose immediately at t = 0.
        lab.step(1.15, 1.15);
        lab
    }

    /// Crossfades the GLB kinetic arm smoothly (`0.45s` blend) to the next skeletal animation clip
    /// (`"Sweep"` ↔ `"Pulse"`), returning `(new_clip_index, clip_name)`.
    pub fn crossfade_next_clip(&mut self) -> (usize, &'static str) {
        let next_idx = (self.active_clip_idx + 1) % self.arm_clips.len();
        let next_clip = self.arm_clips[next_idx];
        let next_action = self.mixer.play(next_clip);
        self.mixer
            .crossfade(self.active_arm_action, next_action, 0.45);
        self.active_arm_action = next_action;
        self.active_clip_idx = next_idx;
        self.crossfade_count = self.crossfade_count.saturating_add(1);
        (next_idx, TIER2_CLIP_NAMES[next_idx])
    }

    /// Currently active skeletal clip index (`0` = `"Sweep"`, `1` = `"Pulse"`).
    #[inline]
    pub const fn active_clip_index(&self) -> usize {
        self.active_clip_idx
    }

    /// Human-readable name of the active skeletal clip (`"Sweep"` or `"Pulse"`).
    #[inline]
    pub const fn active_clip_name(&self) -> &'static str {
        TIER2_CLIP_NAMES[self.active_clip_idx]
    }

    /// Active [`ActionId`] driving the GLB kinetic arm inside [`Self::mixer`].
    #[inline]
    pub const fn active_arm_action(&self) -> ActionId {
        self.active_arm_action
    }

    /// Number of live [`Self::crossfade_next_clip`] transitions triggered so far.
    #[inline]
    pub const fn crossfade_count(&self) -> u32 {
        self.crossfade_count
    }

    /// [`NodeId`] of the imported GLB [`relic_core::SkinnedMesh`] kinetic arm.
    #[inline]
    pub const fn skinned_arm_node(&self) -> NodeId {
        self.skinned_arm
    }

    /// [`NodeId`]s spawned from the Wavefront `.obj` + `.mtl` crystal artifact.
    #[inline]
    pub fn obj_crystal_nodes(&self) -> &[NodeId] {
        &self.crystal_nodes
    }

    /// [`NodeId`] of the morph-target breathing sculpture.
    #[inline]
    pub const fn morph_orb_node(&self) -> NodeId {
        self.morph_orb
    }

    /// [`NodeId`] of the 6,144-triangle SAH BVH twisted torus.
    #[inline]
    pub const fn bvh_knot_node(&self) -> NodeId {
        self.bvh_knot
    }

    /// [`NodeId`]s of the 6 three-tier [`Lod`] colonnade pillars.
    #[inline]
    pub fn lod_pillar_nodes(&self) -> &[NodeId] {
        &self.lod_pillars
    }

    /// [`NodeId`]s of the 14 outer perimeter culling sentinels.
    #[inline]
    pub fn outer_sentinel_nodes(&self) -> &[NodeId] {
        &self.outer_sentinels
    }

    /// World-space surface point on the SAH BVH twisted torus suitable for deterministic picking.
    pub fn bvh_knot_pick_point(&self) -> Vec3 {
        let m = self.scene.world_matrix(self.bvh_knot);
        m.transform_point3(Vec3::new(0.56, 0.0, 0.0))
    }

    /// Advances [`AnimationMixer`], levitating OBJ crystal, counter-rotating HDR neon rings, and
    /// high-poly BVH sculpture deterministically by `dt` seconds.
    pub fn step(&mut self, dt: f32, time: f32) {
        self.scene.time = time;
        if dt > 0.0 {
            self.mixer.update(dt, &mut self.scene);
        }

        if let Some(tf) = self.scene.transform_mut(self.crystal_group) {
            tf.position.y = PLINTH_BASE_Y + 1.38 + (time * 1.7).sin() * 0.09;
            tf.rotation = Quat::from_rotation_y(time * 0.65)
                * Quat::from_rotation_z((time * 1.1).sin() * 0.08);
        }
        if let Some(tf) = self.scene.transform_mut(self.bvh_knot) {
            tf.rotation = Quat::from_euler(
                EulerRot::YXZ,
                0.35 + time * 0.42,
                0.48 + (time * 0.7).sin() * 0.14,
                0.15,
            );
        }
        if let Some(tf) = self.scene.transform_mut(self.neon_ring_cyan) {
            tf.rotation = Quat::from_euler(
                EulerRot::YXZ,
                time * 0.38,
                0.62,
                0.28 + (time * 0.5).sin() * 0.12,
            );
        }
        if let Some(tf) = self.scene.transform_mut(self.neon_ring_solar) {
            tf.rotation = Quat::from_euler(EulerRot::YXZ, -time * 0.52 + 0.8, -0.55, -0.34);
        }
        if let Some(tf) = self.scene.transform_mut(self.hdr_core) {
            tf.position.y = 2.82 + (time * 2.1).sin() * 0.10;
        }
    }

    /// Exact [`Scene::pick`] lookup returning human-readable [`LabPickInfo`] metadata (covering
    /// deformed GLB [`relic_core::SkinnedMesh`], morphed orb, SAH BVH torus, OBJ crystal, and
    /// distance-selected [`Lod`] pillars).
    pub fn pick(&self, ray: &Ray) -> Option<LabPickInfo> {
        let hit = self.scene.pick(ray)?;
        let name = self
            .named_nodes
            .iter()
            .find(|(id, _)| *id == hit.tag)
            .map_or("PostFX Object", |(_, label)| *label);
        Some(LabPickInfo {
            name,
            node: hit.tag,
            face_index: hit.face_index,
            uv: hit.uv,
            normal: hit.normal,
            point: hit.point,
            distance: hit.distance,
        })
    }

    /// Updates live pointer hover raycast readout.
    pub fn update_hover(&mut self, ray: &Ray) -> Option<LabPickInfo> {
        let hit = self.pick(ray);
        self.hovered = hit;
        self.hovered_probed = true;
        hit
    }

    /// Records a primary click raycast readout.
    pub fn record_click(&mut self, ray: &Ray) -> Option<LabPickInfo> {
        let hit = self.pick(ray);
        self.hovered = hit;
        self.hovered_probed = true;
        self.last_clicked = hit;
        self.last_click_probed = true;
        hit
    }

    /// Pins a deterministic raycast hit for headless UI snapshots.
    pub fn pin_hit(&mut self, hit: Option<LabPickInfo>) {
        self.hovered = hit;
        self.hovered_probed = true;
        self.last_clicked = hit;
        self.last_click_probed = true;
    }

    /// Clears hover state when the cursor moves onto a floating 2D HUD panel.
    pub fn clear_hover(&mut self) {
        self.hovered = None;
        self.hovered_probed = false;
    }

    /// Currently hovered hit, if any.
    #[inline]
    pub const fn hovered(&self) -> Option<LabPickInfo> {
        self.hovered
    }

    /// Whether a hover ray has been cast since the last [`Self::clear_hover`].
    #[inline]
    pub const fn hovered_probed(&self) -> bool {
        self.hovered_probed
    }

    /// Most recently clicked hit, if any.
    #[inline]
    pub const fn last_clicked(&self) -> Option<LabPickInfo> {
        self.last_clicked
    }

    /// Whether at least one click ray has been cast in Scene 4.
    #[inline]
    pub const fn last_click_probed(&self) -> bool {
        self.last_click_probed
    }
}

/// Synthesizes an in-memory binary `.glb` asset containing a 4-bone articulated kinetic arm mesh,
/// a `"head_aperture"` morph target on the twin emitter head, and two skeletal + morph animation
/// clips (`"Sweep"` and `"Pulse"`).
fn build_kinetic_arm_glb() -> Vec<u8> {
    let base_y = PLINTH_BASE_Y + 0.82; // Top of the obsidian center pedestal (`y = 0.50`).
    let shoulder_y = base_y + 0.42; // 0.92
    let elbow_y = shoulder_y + 0.96; // 1.88
    let wrist_y = elbow_y + 0.86; // 2.74
    let tip_y = wrist_y + 0.52; // 3.26

    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let mut joints: Vec<[u16; 4]> = Vec::new();
    let mut weights: Vec<[f32; 4]> = Vec::new();
    let mut aperture_deltas: Vec<[f32; 3]> = Vec::new();

    let mut append_part = |part: MeshData,
                           offset: Vec3,
                           weight_fn: &dyn Fn(f32) -> ([u16; 4], [f32; 4]),
                           morph_fn: &dyn Fn(Vec3) -> [f32; 3]| {
        if vertices.len() + part.vertices.len() > usize::from(u16::MAX) {
            return;
        }
        let base_idx = vertices.len() as u16;
        for v in part.vertices {
            let p = Vec3::from(v.pos) + offset;
            let (j, w) = weight_fn(p.y);
            let delta = morph_fn(p);
            vertices.push(Vertex::new(p.to_array(), v.normal, v.uv));
            joints.push(j);
            weights.push(w);
            aperture_deltas.push(delta);
        }
        for idx in part.indices {
            indices.push(base_idx.saturating_add(idx));
        }
    };

    // Smooth 4-joint blend weight curve by bind-space Y height across joint collars.
    let arm_weight = |y: f32| -> ([u16; 4], [f32; 4]) {
        if y < shoulder_y - 0.10 {
            ([0, 1, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else if y < shoulder_y + 0.14 {
            let t = ((y - (shoulder_y - 0.10)) / 0.24).clamp(0.0, 1.0);
            ([0, 1, 0, 0], [1.0 - t, t, 0.0, 0.0])
        } else if y < elbow_y - 0.12 {
            ([1, 2, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else if y < elbow_y + 0.14 {
            let t = ((y - (elbow_y - 0.12)) / 0.26).clamp(0.0, 1.0);
            ([1, 2, 0, 0], [1.0 - t, t, 0.0, 0.0])
        } else if y < wrist_y - 0.10 {
            ([2, 3, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else if y < wrist_y + 0.10 {
            let t = ((y - (wrist_y - 0.10)) / 0.20).clamp(0.0, 1.0);
            ([2, 3, 0, 0], [1.0 - t, t, 0.0, 0.0])
        } else {
            ([3, 2, 0, 0], [1.0, 0.0, 0.0, 0.0])
        }
    };
    let no_morph = |_: Vec3| [0.0_f32; 3];

    // Turret collar + shoulder yoke.
    append_part(
        CylinderGeometry::new(0.34, 0.44, 0.40, 20).to_mesh_data(),
        Vec3::new(0.0, base_y + 0.20, 0.0),
        &arm_weight,
        &no_morph,
    );
    append_part(
        BoxGeometry::new(0.56, 0.30, 0.44).to_mesh_data(),
        Vec3::new(0.0, shoulder_y + 0.02, 0.0),
        &arm_weight,
        &no_morph,
    );
    // Twin upper boom struts + central spine.
    for sx in [-0.17_f32, 0.17] {
        append_part(
            BoxGeometry::new(0.11, 0.92, 0.18).to_mesh_data(),
            Vec3::new(sx, (shoulder_y + elbow_y) * 0.5, 0.0),
            &arm_weight,
            &no_morph,
        );
    }
    // Elbow drum.
    append_part(
        BoxGeometry::new(0.48, 0.24, 0.34).to_mesh_data(),
        Vec3::new(0.0, elbow_y, 0.0),
        &arm_weight,
        &no_morph,
    );
    // Tapered forearm beam.
    append_part(
        CylinderGeometry::new(0.14, 0.21, 0.84, 16).to_mesh_data(),
        Vec3::new(0.0, (elbow_y + wrist_y) * 0.5, 0.0),
        &arm_weight,
        &no_morph,
    );
    // Wrist collar.
    append_part(
        BoxGeometry::new(0.38, 0.16, 0.28).to_mesh_data(),
        Vec3::new(0.0, wrist_y, 0.0),
        &arm_weight,
        &no_morph,
    );
    // Twin articulated pincer prongs whose morph target flares them outward & extends the tips!
    for sx in [-1.0_f32, 1.0] {
        let claw_morph = move |p: Vec3| -> [f32; 3] {
            let factor = ((p.y - wrist_y) / (tip_y - wrist_y).max(0.1)).clamp(0.0, 1.0);
            [sx * 0.24 * factor, 0.20 * factor, 0.0]
        };
        append_part(
            BoxGeometry::new(0.09, 0.50, 0.14).to_mesh_data(),
            Vec3::new(sx * 0.15, (wrist_y + tip_y) * 0.5, 0.0),
            &arm_weight,
            &claw_morph,
        );
    }

    let arm_mesh = MeshData::new(vertices, indices);
    let arm_mat = StandardMaterial::metal_hex(0xf4be44, 0.22).with_rim(0.35);

    let mut builder = GlbBuilder::new();
    let mat_idx = builder.add_standard_material("kinetic_gold", &arm_mat);
    let mesh_idx = builder.add_skinned_mesh(
        "kinetic_arm_mesh",
        arm_mesh,
        Some(mat_idx),
        joints,
        weights,
        vec![ImportedMorphTarget::new("head_aperture", aperture_deltas)],
        vec![0.15],
    );

    // Hierarchy: turret_yaw -> shoulder_pitch -> elbow_pitch -> wrist_roll.
    let wrist_idx = builder.add_node(ImportedNode::new(
        "wrist_roll",
        Transform::from_xyz(0.0, wrist_y - elbow_y, 0.0),
    ));
    let elbow_idx = builder.add_node(
        ImportedNode::new(
            "elbow_pitch",
            Transform::from_xyz(0.0, elbow_y - shoulder_y, 0.0),
        )
        .with_children(vec![wrist_idx]),
    );
    let shoulder_idx = builder.add_node(
        ImportedNode::new(
            "shoulder_pitch",
            Transform::from_xyz(0.0, shoulder_y - base_y, 0.0),
        )
        .with_children(vec![elbow_idx]),
    );
    let turret_idx = builder.add_node(
        ImportedNode::new("turret_yaw", Transform::from_xyz(0.0, base_y, 0.0))
            .with_children(vec![shoulder_idx]),
    );
    let skin_mesh_node_idx = builder.add_node(
        ImportedNode::new("kinetic_arm", Transform::IDENTITY)
            .with_mesh(mesh_idx)
            .with_skin(0),
    );
    builder.set_root_nodes(vec![turret_idx, skin_mesh_node_idx]);

    builder.add_skin(ImportedSkin::new(
        "kinetic_arm_skin",
        vec![turret_idx, shoulder_idx, elbow_idx, wrist_idx],
        vec![
            Mat4::from_translation(Vec3::new(0.0, -base_y, 0.0)),
            Mat4::from_translation(Vec3::new(0.0, -shoulder_y, 0.0)),
            Mat4::from_translation(Vec3::new(0.0, -elbow_y, 0.0)),
            Mat4::from_translation(Vec3::new(0.0, -wrist_y, 0.0)),
        ],
    ));

    // Helper packing CubicSpline quaternion triplets `[0_tangent, quat_value, 0_tangent]`.
    let pack_cubic_quats = |quats: &[Quat]| -> Vec<f32> {
        let mut flat = Vec::with_capacity(quats.len() * 12);
        for q in quats {
            flat.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
            flat.extend_from_slice(&[q.x, q.y, q.z, q.w]);
            flat.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
        }
        flat
    };
    let pack_linear_quats = |quats: &[Quat]| -> Vec<f32> {
        let mut flat = Vec::with_capacity(quats.len() * 4);
        for q in quats {
            flat.extend_from_slice(&[q.x, q.y, q.z, q.w]);
        }
        flat
    };

    // Clip 0 ("Sweep"): sweeping turret yaw + CubicSpline shoulder/elbow reach + claw breathing.
    builder.add_animation(ImportedAnimation::new(
        "Sweep",
        vec![
            ImportedAnimationChannel::new(
                turret_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::Linear,
                vec![0.0, 1.2, 2.6, 4.0],
                pack_linear_quats(&[
                    Quat::from_rotation_y(-0.35),
                    Quat::from_rotation_y(0.52),
                    Quat::from_rotation_y(-0.62),
                    Quat::from_rotation_y(-0.35),
                ]),
            ),
            ImportedAnimationChannel::new(
                shoulder_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::CubicSpline,
                vec![0.0, 1.2, 2.6, 4.0],
                pack_cubic_quats(&[
                    Quat::from_rotation_z(-0.42),
                    Quat::from_rotation_z(-0.68),
                    Quat::from_rotation_z(0.46),
                    Quat::from_rotation_z(-0.42),
                ]),
            ),
            ImportedAnimationChannel::new(
                elbow_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::CubicSpline,
                vec![0.0, 1.2, 2.6, 4.0],
                pack_cubic_quats(&[
                    Quat::from_rotation_z(-0.55),
                    Quat::from_rotation_z(-0.88),
                    Quat::from_rotation_z(0.72),
                    Quat::from_rotation_z(-0.55),
                ]),
            ),
            ImportedAnimationChannel::new(
                wrist_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::Linear,
                vec![0.0, 2.0, 4.0],
                pack_linear_quats(&[
                    Quat::from_rotation_y(0.0),
                    Quat::from_rotation_y(PI),
                    Quat::from_rotation_y(TAU),
                ]),
            ),
            ImportedAnimationChannel::new(
                skin_mesh_node_idx,
                ImportedChannelProperty::MorphWeights,
                ImportedInterpolation::Linear,
                vec![0.0, 1.2, 2.6, 4.0],
                vec![0.10, 0.95, 0.25, 0.10],
            ),
        ],
    ));

    // Clip 1 ("Pulse"): distinct high-reach salute & forward strike cadence for live crossfading.
    builder.add_animation(ImportedAnimation::new(
        "Pulse",
        vec![
            ImportedAnimationChannel::new(
                turret_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::Linear,
                vec![0.0, 0.8, 1.6, 2.4],
                pack_linear_quats(&[
                    Quat::from_rotation_y(0.85),
                    Quat::from_rotation_y(0.15),
                    Quat::from_rotation_y(-0.75),
                    Quat::from_rotation_y(0.85),
                ]),
            ),
            ImportedAnimationChannel::new(
                shoulder_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::CubicSpline,
                vec![0.0, 0.8, 1.6, 2.4],
                pack_cubic_quats(&[
                    Quat::from_rotation_x(0.55),
                    Quat::from_rotation_x(-0.35),
                    Quat::from_rotation_x(0.68),
                    Quat::from_rotation_x(0.55),
                ]),
            ),
            ImportedAnimationChannel::new(
                elbow_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::CubicSpline,
                vec![0.0, 0.8, 1.6, 2.4],
                pack_cubic_quats(&[
                    Quat::from_rotation_x(0.82),
                    Quat::from_rotation_x(-0.48),
                    Quat::from_rotation_x(0.95),
                    Quat::from_rotation_x(0.82),
                ]),
            ),
            ImportedAnimationChannel::new(
                skin_mesh_node_idx,
                ImportedChannelProperty::MorphWeights,
                ImportedInterpolation::CubicSpline,
                vec![0.0, 1.2, 2.4],
                vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ),
        ],
    ));

    builder.build()
}

/// Synthesizes a multi-material Wavefront `.obj` + `.mtl` faceted crystal artifact (`CrystalGem` +
/// `GoldCrown` bezel ring).
fn synthesize_crystal_obj_and_mtl() -> (String, String) {
    let mtl = String::from(
        "newmtl CrystalGem\n\
         Kd 0.24 0.82 1.00\n\
         Pm 0.20\n\
         Pr 0.08\n\
         Ke 0.35 0.65 0.95\n\
         \n\
         newmtl GoldCrown\n\
         Kd 1.00 0.78 0.26\n\
         Pm 0.92\n\
         Pr 0.18\n",
    );

    let sides = 8_usize;
    let mut obj = String::from("mtllib crystal.mtl\no CrystalArtifact\nusemtl CrystalGem\n");
    #[expect(
        clippy::let_underscore_must_use,
        reason = "fmt::Write on String is infallible"
    )]
    {
        // Vertex 1: top apex; Vertex 2: bottom apex.
        let _ = writeln!(obj, "v 0.0 0.68 0.0");
        let _ = writeln!(obj, "v 0.0 -0.56 0.0");
        // Vertices 3..=10: upper girdle; 11..=18: lower girdle.
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * TAU;
            let _ = writeln!(obj, "v {:.5} 0.14 {:.5}", a.cos() * 0.36, a.sin() * 0.36);
        }
        for i in 0..sides {
            let a = ((i as f32 + 0.5) / sides as f32) * TAU;
            let _ = writeln!(obj, "v {:.5} -0.14 {:.5}", a.cos() * 0.30, a.sin() * 0.30);
        }
        for i in 0..sides {
            let u0 = 3 + i;
            let u1 = 3 + (i + 1) % sides;
            let l0 = 11 + i;
            let l1 = 11 + (i + 1) % sides;
            // Top crown triangles, middle facets, bottom pavilion triangles (outward CCW).
            let _ = writeln!(obj, "f 1 {u1} {u0}");
            let _ = writeln!(obj, "f {u0} {u1} {l0}");
            let _ = writeln!(obj, "f {u1} {l1} {l0}");
            let _ = writeln!(obj, "f 2 {l0} {l1}");
        }

        // Second submesh: octagonal golden bezel ring (`19..=34`) using quad faces (`f a b c d`).
        obj.push_str("g GoldSetting\nusemtl GoldCrown\n");
        let base = 19_usize;
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * TAU;
            let (c, s) = (a.cos(), a.sin());
            let _ = writeln!(obj, "v {:.5} -0.05 {:.5}", c * 0.44, s * 0.44);
            let _ = writeln!(obj, "v {:.5} -0.22 {:.5}", c * 0.48, s * 0.48);
        }
        for i in 0..sides {
            let t0 = base + i * 2;
            let b0 = t0 + 1;
            let t1 = base + ((i + 1) % sides) * 2;
            let b1 = t1 + 1;
            let _ = writeln!(obj, "f {t0} {t1} {b1} {b0}");
        }
    }

    (obj, mtl)
}

/// Builds a 36-segment sphere [`Geometry`] plus two sculptural [`MorphTarget`]s (`"star_flutes"`
/// and `"crown_spire"`) with analytic normal deltas.
fn build_morph_breathing_orb() -> (Geometry, Vec<MorphTarget>) {
    let geom = SphereGeometry::new(0.56, 36);
    let base = geom.to_mesh_data();
    let mut flute_pos = Vec::with_capacity(base.vertices.len());
    let mut flute_nrm = Vec::with_capacity(base.vertices.len());
    let mut spire_pos = Vec::with_capacity(base.vertices.len());

    for v in &base.vertices {
        let p = Vec3::from(v.pos);
        let n = Vec3::from(v.normal).normalize_or(Vec3::Y);
        let angle = p.z.atan2(p.x);
        let eq = (1.0 - n.y * n.y).clamp(0.0, 1.0);
        let lobe = (angle * 5.0).cos() * eq;
        let disp = n * (0.19 * lobe);
        flute_pos.push(disp.to_array());
        flute_nrm.push(
            (Vec3::new(-angle.sin(), 0.0, angle.cos()) * (0.25 * (angle * 5.0).sin())).to_array(),
        );

        let crown = n.y.abs().powi(2) * n.y.signum() * 0.24;
        spire_pos.push([-p.x * 0.14, crown, -p.z * 0.14]);
    }

    let targets = vec![
        MorphTarget::new("star_flutes", flute_pos).with_normal_deltas(flute_nrm),
        MorphTarget::new("crown_spire", spire_pos),
    ];
    (geom, targets)
}

/// Builds a `6,144`-triangle twisted 5-flute torus [`MeshData`] exercising 12-bin SAH [`relic_core::Bvh`]
/// raycasting (`>= 24` triangles).
fn build_high_poly_twisted_torus(
    major_r: f32,
    minor_r: f32,
    radial_segs: u32,
    tubular_segs: u32,
) -> MeshData {
    let rs = radial_segs.max(8) as usize;
    let ts = tubular_segs.max(12) as usize;
    let mut vertices = Vec::with_capacity((rs + 1) * (ts + 1));
    let mut indices = Vec::with_capacity(rs * ts * 6);

    for j in 0..=ts {
        let u = j as f32 / ts as f32;
        let phi = u * TAU;
        let (cp, sp) = (phi.cos(), phi.sin());
        let center = Vec3::new(major_r * cp, major_r * sp, 0.0);
        let radial_dir = Vec3::new(cp, sp, 0.0);

        for i in 0..=rs {
            let v = i as f32 / rs as f32;
            let theta = v * TAU;
            let flute = 1.0 + 0.22 * (theta * 4.0 + phi * 3.0).cos();
            let r = minor_r * flute;
            let local_n = (radial_dir * theta.cos() + Vec3::Z * theta.sin()).normalize_or(Vec3::Z);
            let pos = center + local_n * r;
            vertices.push(Vertex::new(pos.to_array(), local_n.to_array(), [u, v]));
        }
    }

    let stride = rs + 1;
    for j in 0..ts {
        for i in 0..rs {
            let a = (j * stride + i) as u16;
            let b = ((j + 1) * stride + i) as u16;
            let c = ((j + 1) * stride + i + 1) as u16;
            let d = (j * stride + i + 1) as u16;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }
    MeshData::new(vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::PerspectiveCamera;

    use crate::perf::{RenderStatsSnapshot, SceneKind};

    #[test]
    fn tier2_lab_instantiates_glb_rig_obj_crystal_morphs_lods_bvh_and_crossfades() {
        let mut lab = Tier2Lab::new();
        assert_eq!(lab.scene.skinned_meshes().len(), 1);
        assert_eq!(lab.obj_crystal_nodes().len(), 2);
        assert_eq!(lab.scene.lods().len(), 6);
        assert_eq!(lab.outer_sentinel_nodes().len(), 14);
        assert_eq!(lab.active_clip_index(), 0);
        assert_eq!(lab.active_clip_name(), "Sweep");

        // Verify home camera frustum culls behind-camera outer sentinels while keeping LOD pillars active!
        let preset = SceneKind::Tier2Lab.home_camera_with_hud(true);
        let eye = preset.focus
            + Vec3::new(
                preset.yaw.sin() * preset.pitch.cos(),
                preset.pitch.sin(),
                preset.yaw.cos() * preset.pitch.cos(),
            ) * preset.distance;
        let cam = PerspectiveCamera::new(preset.fov_y, 1408.0 / 768.0, 0.1, 100.0)
            .look_at(eye, preset.focus)
            .into_camera();
        let snap = RenderStatsSnapshot::from_scene_with_camera(&lab.scene, Some(&cam), 2, 8, 2);
        assert!(
            snap.culled_meshes >= 6,
            "outer perimeter sentinels must exercise frustum culling, got {}",
            snap.culled_meshes
        );
        assert!(
            snap.active_lods >= 4,
            "colonnade LOD pillars must be visible in home view, got {}",
            snap.active_lods
        );

        // SAH BVH exact picking on the 6,144-triangle twisted torus.
        let target = lab.bvh_knot_pick_point();
        let ray = Ray::new(cam.eye, (target - cam.eye).normalize());
        let hit = lab.record_click(&ray).expect("BVH knot hit");
        assert_eq!(hit.node, lab.bvh_knot_node());
        assert!(hit.face_index.is_some());

        // Crossfade from "Sweep" -> "Pulse" and step mixer: joint pose & crossfade counter advance!
        let arm_aabb_before = lab.scene.skinned_meshes()[0]
            .world_aabb(&lab.scene.graph().world_matrices())
            .expect("arm aabb");
        let (next_idx, next_name) = lab.crossfade_next_clip();
        assert_eq!((next_idx, next_name), (1, "Pulse"));
        assert_eq!(lab.crossfade_count(), 1);
        lab.step(0.35, 1.50);
        let arm_aabb_after = lab.scene.skinned_meshes()[0]
            .world_aabb(&lab.scene.graph().world_matrices())
            .expect("arm aabb after crossfade");
        assert!(
            arm_aabb_before.max.distance(arm_aabb_after.max) > 0.02
                || arm_aabb_before.min.distance(arm_aabb_after.min) > 0.02,
            "crossfade + step must deform SkinnedMesh pose"
        );
    }
}
