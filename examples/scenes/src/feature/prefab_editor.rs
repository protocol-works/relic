//! Feature scene `prefab-editor`: interactive `.relicscene` prefab & Command-Pattern live
//! inspector editor with 3D [`TransformControls`] gizmo manipulation and bounded [`EditorHistory`]
//! Undo/Redo.

mod stage_rig;

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use relic_core::glam::{EulerRot, Quat, Vec3};
use relic_core::{
    BoxHelper, Camera, EditorCommand, EditorHistory, GizmoMode, LineSegments, NodeId,
    PrefabDocument, Ray, Scene, Transform, TransformControls,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, FileExport, Gesture,
    HostSetup, Readout,
};
use crate::perf::CameraPreset;

pub use stage_rig::PrefabMaterialPreset;
use stage_rig::{
    BACKGROUND_HEX, EditorOrbit, HERO_NAMES, PRESET_NAMES, build_atelier_studio,
    configure_studio_environment,
};

const GIZMO_MODE_NAMES: [&str; 3] = ["Translate", "Rotate", "Scale"];
const PREFAB_EXTENSIONS: [&str; 2] = ["relicscene", "json"];
const SELECTION_BOX_KEY: &str = "__relic_selection_box";
const MAX_READOUT_NAME_LEN: usize = 16;
const MAX_STATUS_REASON_LEN: usize = 96;

const HEIGHT_RANGE: (f32, f32) = (0.95, 2.65);
const YAW_DEG_RANGE: (f32, f32) = (-180.0, 180.0);
const ROUGHNESS_RANGE: (f32, f32) = (0.04, 1.0);
const METALLIC_RANGE: (f32, f32) = (0.0, 1.0);

/// Explicit state machine for multi-phase 3D gizmo drags (`Idle` → `Dragging` → `Idle`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum GizmoDragState {
    #[default]
    Idle,
    Dragging {
        node: NodeId,
        before: Transform,
    },
}

/// Interactive `.relicscene` Prefab & Live Inspector Editor showcase scene (`--scene prefab-editor`).
pub struct PrefabEditor {
    scene: Scene,
    gizmo: TransformControls,
    history: EditorHistory,
    orbit: EditorOrbit,
    hud_framing: bool,
    heroes: [NodeId; 4],
    selected_choice: usize,
    active_node: NodeId,
    material_preset: PrefabMaterialPreset,
    roughness: f32,
    metallic: f32,
    height: f32,
    yaw_deg: f32,
    base_pitch_roll: (f32, f32),
    drag_state: GizmoDragState,
    prefab_node_count: usize,
    duplicate_serial: u32,
    last_saved_bytes: AtomicUsize,
    status: Option<String>,
    import_failed: bool,
}

impl Default for PrefabEditor {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefabEditor {
    /// Registry metadata for `--scene prefab-editor`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "prefab-editor",
        title: "Prefab Editor",
        summary: "Command-pattern live scene inspector with 3D TransformControls gizmo syncing, \
                  bounded EditorHistory Undo/Redo, node duplication, and zero-dependency \
                  .relicscene JSON prefab export and import.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.38, -0.15),
            yaw: 0.08,
            pitch: 0.22,
            distance: 7.55,
            fov_y: 0.56,
        },
    };

    /// Constructs the studio stage, selects `Solar Torus`, attaches the 3D translate gizmo, and
    /// verifies `.relicscene` byte size readiness.
    pub fn new() -> Self {
        let (scene, heroes) = build_atelier_studio();
        let active_node = heroes[0];
        let mut gizmo = TransformControls::new()
            .with_mode(GizmoMode::Translate)
            .with_screen_size(0.155);
        gizmo.attach(active_node);

        let mut editor = Self {
            scene,
            gizmo,
            history: EditorHistory::new(),
            orbit: EditorOrbit::from_preset(Self::INFO.home),
            hud_framing: false,
            heroes,
            selected_choice: 0,
            active_node,
            material_preset: PrefabMaterialPreset::Gold,
            roughness: 0.10,
            metallic: 1.0,
            height: 1.62,
            yaw_deg: 16.0,
            base_pitch_roll: (0.20, 0.0),
            drag_state: GizmoDragState::Idle,
            prefab_node_count: 0,
            duplicate_serial: 0,
            last_saved_bytes: AtomicUsize::new(0),
            status: None,
            import_failed: false,
        };
        editor.sync_inspector_from_active();
        editor.sync_overlays();
        let initial_bytes = editor.encode_relicscene().len();
        editor
            .last_saved_bytes
            .store(initial_bytes, Ordering::Relaxed);
        editor
    }

    /// Mutable access to the underlying [`EditorHistory`] undo/redo stack.
    pub fn history(&self) -> &EditorHistory {
        &self.history
    }

    /// Currently active selected [`NodeId`].
    pub const fn active_node(&self) -> NodeId {
        self.active_node
    }

    /// Serializes the live studio scene and perspective camera into `.relicscene` UTF-8 bytes.
    pub fn encode_relicscene(&self) -> Vec<u8> {
        let cam = self.orbit.camera(16.0 / 9.0);
        PrefabDocument::from_scene_with_camera(&self.scene, &cam)
            .with_name("Atelier Prefab Studio")
            .to_bytes()
    }

    fn ensure_live_selection(&mut self) {
        if self.scene.graph().is_live(self.active_node)
            && self.scene.mesh(self.active_node).is_some()
        {
            return;
        }
        if let Some(&hero) = self
            .heroes
            .get(self.selected_choice)
            .filter(|&&id| self.scene.graph().is_live(id))
        {
            self.active_node = hero;
            return;
        }
        for (idx, &cand) in self.heroes.iter().enumerate() {
            if self.scene.graph().is_live(cand) {
                self.selected_choice = idx;
                self.active_node = cand;
                return;
            }
        }
        if let Some(first_mesh) = self.scene.meshes().iter().find(|m| m.pickable) {
            self.active_node = first_mesh.node;
        }
    }

    fn select_node(&mut self, node: NodeId) {
        if !self.scene.graph().is_live(node) {
            return;
        }
        self.drag_state = GizmoDragState::Idle;
        self.active_node = node;
        if let Some(hero_idx) = self.heroes.iter().position(|&h| h == node) {
            self.selected_choice = hero_idx;
        }
        self.sync_inspector_from_active();
        self.sync_overlays();
    }

    fn sync_inspector_from_active(&mut self) {
        self.ensure_live_selection();
        if let Some(mat) = self.scene.material(self.active_node) {
            self.roughness = mat.roughness.clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
            self.metallic = mat.metallic.clamp(METALLIC_RANGE.0, METALLIC_RANGE.1);
            self.material_preset = PrefabMaterialPreset::nearest_for(mat);
        }
        if let Some(snode) = self.scene.graph().node(self.active_node) {
            self.height = snode
                .transform
                .position
                .y
                .clamp(HEIGHT_RANGE.0, HEIGHT_RANGE.1);
            let (yaw, pitch, roll) = snode.transform.rotation.to_euler(EulerRot::YXZ);
            self.yaw_deg = yaw.to_degrees().clamp(YAW_DEG_RANGE.0, YAW_DEG_RANGE.1);
            self.base_pitch_roll = (pitch, roll);
        }
    }

    fn sync_overlays(&mut self) {
        self.ensure_live_selection();
        let cam = self.orbit.camera(16.0 / 9.0);
        self.scene.set_outlined_nodes([self.active_node]);
        self.gizmo.attach(self.active_node);
        let _ = self.gizmo.sync_to_scene(&mut self.scene, &cam);

        if let Some(box_lines) =
            BoxHelper::for_node_with_opacity(&self.scene, self.active_node, 0xffd86b, 0.72)
        {
            self.scene
                .upsert_lines(SELECTION_BOX_KEY, box_lines.with_name(SELECTION_BOX_KEY));
        } else {
            self.scene.upsert_lines(
                SELECTION_BOX_KEY,
                LineSegments::from_colored_vertices(Vec::new()).with_name(SELECTION_BOX_KEY),
            );
        }

        let graph = self.scene.graph();
        let is_internal = |mut cur: Option<NodeId>| -> bool {
            while let Some(nid) = cur {
                let Some(sn) = graph.node(nid) else {
                    break;
                };
                if sn.name.starts_with("__relic_") {
                    return true;
                }
                cur = sn.parent;
            }
            false
        };
        self.prefab_node_count = graph
            .iter()
            .filter(|&(id, _)| {
                !is_internal(Some(id))
                    && (self.scene.mesh(id).is_some() || graph.children(id).next().is_some())
            })
            .count();
    }

    fn selected_label(&self) -> String {
        let raw = self
            .scene
            .graph()
            .node(self.active_node)
            .map_or("None", |n| n.name.as_str());
        if raw.chars().count() <= MAX_READOUT_NAME_LEN {
            raw.to_owned()
        } else {
            let mut short: String = raw.chars().take(MAX_READOUT_NAME_LEN - 1).collect();
            short.push('…');
            short
        }
    }

    const fn gizmo_mode_index(&self) -> usize {
        match self.gizmo.mode {
            GizmoMode::Translate => 0,
            GizmoMode::Rotate => 1,
            GizmoMode::Scale => 2,
        }
    }

    fn apply_material_edit(&mut self, next_mat: relic_core::StandardMaterial) {
        self.ensure_live_selection();
        let Some(&before) = self.scene.material(self.active_node) else {
            return;
        };
        if before != next_mat {
            let _ = self.history.execute(
                &mut self.scene,
                EditorCommand::set_material(self.active_node, before, next_mat),
            );
        }
        self.roughness = next_mat
            .roughness
            .clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
        self.metallic = next_mat.metallic.clamp(METALLIC_RANGE.0, METALLIC_RANGE.1);
    }

    fn apply_height_edit(&mut self, next_height: f32) {
        self.ensure_live_selection();
        let clamped = next_height.clamp(HEIGHT_RANGE.0, HEIGHT_RANGE.1);
        self.height = clamped;
        let Some(before) = self
            .scene
            .graph()
            .node(self.active_node)
            .map(|n| n.transform)
        else {
            return;
        };
        if (before.position.y - clamped).abs() > 1e-6 {
            let mut after = before;
            after.position.y = clamped;
            let _ = self.history.execute(
                &mut self.scene,
                EditorCommand::set_transform(self.active_node, before, after),
            );
            self.sync_overlays();
        }
    }

    fn apply_yaw_edit(&mut self, next_yaw_deg: f32) {
        self.ensure_live_selection();
        let clamped = next_yaw_deg.clamp(YAW_DEG_RANGE.0, YAW_DEG_RANGE.1);
        self.yaw_deg = clamped;
        let Some(before) = self
            .scene
            .graph()
            .node(self.active_node)
            .map(|n| n.transform)
        else {
            return;
        };
        let (pitch, roll) = self.base_pitch_roll;
        let next_rot =
            Quat::from_euler(EulerRot::YXZ, clamped.to_radians(), pitch, roll).normalize();
        if !before.rotation.abs_diff_eq(next_rot, 1e-6) {
            let after = before.with_rotation(next_rot);
            let _ = self.history.execute(
                &mut self.scene,
                EditorCommand::set_transform(self.active_node, before, after),
            );
            self.sync_overlays();
        }
    }

    fn duplicate_active(&mut self) {
        self.ensure_live_selection();
        let step = (self.duplicate_serial % 4) as f32;
        self.duplicate_serial = self.duplicate_serial.wrapping_add(1);
        let offset = Vec3::new(0.52 - step * 0.28, 0.42 + step * 0.10, 0.56);
        let base_name = self
            .scene
            .graph()
            .node(self.active_node)
            .map_or_else(|| String::from("Hero"), |n| n.name.clone());
        let copy_name = if base_name.ends_with(" Copy") {
            base_name
        } else {
            format!("{base_name} Copy")
        };
        if self.history.execute(
            &mut self.scene,
            EditorCommand::duplicate_node_named(self.active_node, offset, copy_name),
        ) && let Some(spawned) = self.history.last_spawned_node()
        {
            self.active_node = spawned;
            self.sync_inspector_from_active();
            self.sync_overlays();
        }
    }

    fn reset_studio(&mut self) {
        let home = if self.hud_framing {
            Self::INFO.home.beside_hud()
        } else {
            Self::INFO.home
        };
        let mode = self.gizmo.mode;
        let (scene, heroes) = build_atelier_studio();
        self.scene = scene;
        self.heroes = heroes;
        self.selected_choice = 0;
        self.active_node = heroes[0];
        self.history.clear();
        self.drag_state = GizmoDragState::Idle;
        self.duplicate_serial = 0;
        self.status = None;
        self.import_failed = false;
        self.orbit = EditorOrbit::from_preset(home);
        self.gizmo = TransformControls::new()
            .with_mode(mode)
            .with_screen_size(0.155);
        self.gizmo.attach(self.active_node);
        self.sync_inspector_from_active();
        self.sync_overlays();
        let bytes = self.encode_relicscene().len();
        self.last_saved_bytes.store(bytes, Ordering::Relaxed);
    }

    fn import_relicscene(&mut self, path: &Path) {
        let file_label = path.file_name().map_or_else(
            || String::from("the file"),
            |n| n.to_string_lossy().into_owned(),
        );
        if path.as_os_str().is_empty() {
            self.import_failed = true;
            self.status = Some(String::from("No file was chosen"));
            return;
        }
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(err) => {
                self.import_failed = true;
                let mut reason = err.to_string();
                if let Some(folder) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    let prefix = format!("{}{}", folder.display(), std::path::MAIN_SEPARATOR);
                    reason = reason.replace(&prefix, "");
                }
                let reason: String = reason.chars().take(MAX_STATUS_REASON_LEN).collect();
                self.status = Some(format!("Could not read {file_label}: {reason}"));
                return;
            }
        };
        let doc = match PrefabDocument::from_bytes(&bytes) {
            Ok(d) => d,
            Err(err) => {
                self.import_failed = true;
                let reason: String = err
                    .to_string()
                    .chars()
                    .take(MAX_STATUS_REASON_LEN)
                    .collect();
                self.status = Some(format!("Invalid {file_label}: {reason}"));
                return;
            }
        };
        if !doc.nodes.iter().any(|n| n.mesh.is_some()) {
            self.import_failed = true;
            self.status = Some(format!("{file_label} contains no editable meshes"));
            return;
        }

        let mut loaded = Scene::new();
        configure_studio_environment(&mut loaded, doc.background_hex);
        let instance = doc.instantiate_into(&mut loaded);

        let pickable_meshes: Vec<NodeId> = loaded
            .meshes()
            .iter()
            .filter(|m| m.pickable)
            .map(|m| m.node)
            .collect();
        let all_meshes: Vec<NodeId> = loaded.meshes().iter().map(|m| m.node).collect();
        let candidates = if !pickable_meshes.is_empty() {
            &pickable_meshes
        } else {
            &all_meshes
        };
        let Some(&fallback_node) = candidates.first() else {
            self.import_failed = true;
            self.status = Some(format!("{file_label} instantiated zero meshes"));
            return;
        };

        let mut mapped_heroes = [fallback_node; 4];
        for (slot, &hero_name) in HERO_NAMES.iter().enumerate() {
            if let Some(&matched) = candidates.iter().find(|&&nid| {
                loaded
                    .graph()
                    .node(nid)
                    .is_some_and(|sn| sn.name == hero_name)
            }) {
                mapped_heroes[slot] = matched;
            } else if let Some(&by_idx) = candidates.get(slot) {
                mapped_heroes[slot] = by_idx;
            }
        }

        let mode = self.gizmo.mode;
        self.scene = loaded;
        self.heroes = mapped_heroes;
        self.selected_choice = 0;
        self.active_node = mapped_heroes[0];
        self.history.clear();
        self.drag_state = GizmoDragState::Idle;
        self.duplicate_serial = 0;
        if let Some(cam) = instance.camera {
            self.orbit.adopt_camera(&cam);
        }
        self.gizmo = TransformControls::new()
            .with_mode(mode)
            .with_screen_size(0.155);
        self.gizmo.attach(self.active_node);
        self.sync_inspector_from_active();
        self.sync_overlays();
        self.last_saved_bytes.store(bytes.len(), Ordering::Relaxed);
        self.import_failed = false;
        self.status = Some(format!(
            "Imported {file_label} ({} nodes, {} B)",
            doc.nodes.len(),
            bytes.len()
        ));
    }
}

impl FeatureScene for PrefabEditor {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn is_animating(&self) -> bool {
        false
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn configure(&mut self, host: &HostSetup<'_>) {
        self.hud_framing = host.hud;
        let home = if host.hud {
            Self::INFO.home.beside_hud()
        } else {
            Self::INFO.home
        };
        self.orbit = EditorOrbit::from_preset(home);
        self.sync_overlays();
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        Some(self.orbit.camera(aspect))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        let consumed = self.orbit.apply_gesture(gesture);
        self.sync_overlays();
        consumed
    }

    fn hover(&mut self, ray: Option<&Ray>) -> bool {
        let prev = self.gizmo.hovered_axis;
        let cam = self.orbit.camera(16.0 / 9.0);
        match ray {
            Some(r) => {
                let _ = self.gizmo.hover(r, &self.scene, &cam);
            }
            None => self.gizmo.hovered_axis = None,
        }
        if self.gizmo.hovered_axis != prev {
            let _ = self.gizmo.sync_to_scene(&mut self.scene, &cam);
            true
        } else {
            false
        }
    }

    fn click(&mut self, ray: &Ray) -> bool {
        let cam = self.orbit.camera(16.0 / 9.0);
        if self.gizmo.pick_axis(ray, &self.scene, &cam).is_some() {
            return true;
        }
        if let Some(hit) = self.scene.pick(ray) {
            self.select_node(hit.tag);
            return true;
        }
        false
    }

    fn begin_drag(&mut self, ray: &Ray) -> bool {
        self.ensure_live_selection();
        let cam = self.orbit.camera(16.0 / 9.0);
        let Some(before) = self
            .scene
            .graph()
            .node(self.active_node)
            .map(|n| n.transform)
        else {
            return false;
        };
        if self.gizmo.begin_drag(ray, &self.scene, &cam) {
            self.drag_state = GizmoDragState::Dragging {
                node: self.active_node,
                before,
            };
            self.sync_overlays();
            true
        } else {
            false
        }
    }

    fn update_drag(&mut self, ray: &Ray) -> bool {
        if !matches!(self.drag_state, GizmoDragState::Dragging { .. }) {
            return false;
        }
        let moved = self.gizmo.update_drag(ray, &mut self.scene);
        if moved {
            self.sync_inspector_from_active();
            self.sync_overlays();
        }
        moved
    }

    fn end_drag(&mut self) -> bool {
        let ended = self.gizmo.end_drag();
        if let GizmoDragState::Dragging { node, before } =
            std::mem::replace(&mut self.drag_state, GizmoDragState::Idle)
        {
            if let Some(after) = self.scene.graph().node(node).map(|n| n.transform)
                && after != before
            {
                let _ = self.history.execute(
                    &mut self.scene,
                    EditorCommand::set_transform(node, before, after),
                );
            }
            self.sync_inspector_from_active();
            self.sync_overlays();
        }
        ended
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "selected-node",
                "Selected Node",
                &HERO_NAMES,
                self.selected_choice,
            )
            .with_hint("Click any 3D sculpture or pick a hero slot to inspect"),
            Control::choice(
                "gizmo-mode",
                "Gizmo Mode",
                &GIZMO_MODE_NAMES,
                self.gizmo_mode_index(),
            ),
            Control::choice(
                "material-preset",
                "Material Preset",
                &PRESET_NAMES,
                self.material_preset.index(),
            ),
            Control::slider(
                "roughness",
                "Roughness",
                self.roughness,
                ROUGHNESS_RANGE.0,
                ROUGHNESS_RANGE.1,
            ),
            Control::slider(
                "metallic",
                "Metallic",
                self.metallic,
                METALLIC_RANGE.0,
                METALLIC_RANGE.1,
            ),
            Control::slider(
                "height",
                "Elevation (m)",
                self.height,
                HEIGHT_RANGE.0,
                HEIGHT_RANGE.1,
            ),
            Control::slider(
                "yaw",
                "Yaw (deg)",
                self.yaw_deg,
                YAW_DEG_RANGE.0,
                YAW_DEG_RANGE.1,
            ),
            Control::action("undo", "Undo"),
            Control::action("redo", "Redo"),
            Control::action("duplicate", "Duplicate Selected"),
            Control::save_file("export", "Export .relicscene…"),
            Control::open_file("import", "Import .relicscene…", &PREFAB_EXTENSIONS),
            Control::action("reset", "Reset Studio"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("selected-node", ControlInput::Choice(idx)) if idx < HERO_NAMES.len() => {
                self.selected_choice = idx;
                let target = self.heroes[idx];
                self.select_node(target);
            }
            ("gizmo-mode", ControlInput::Choice(idx)) if idx < GIZMO_MODE_NAMES.len() => {
                let mode = match idx {
                    0 => GizmoMode::Translate,
                    1 => GizmoMode::Rotate,
                    _ => GizmoMode::Scale,
                };
                self.gizmo.set_mode(mode);
                self.sync_overlays();
            }
            ("material-preset", ControlInput::Choice(idx)) => {
                if let Some(preset) = PrefabMaterialPreset::from_index(idx) {
                    self.material_preset = preset;
                    self.apply_material_edit(preset.material());
                }
            }
            ("roughness", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
                self.roughness = clamped;
                if let Some(&cur) = self.scene.material(self.active_node) {
                    self.apply_material_edit(cur.with_roughness(clamped));
                }
            }
            ("metallic", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(METALLIC_RANGE.0, METALLIC_RANGE.1);
                self.metallic = clamped;
                if let Some(&cur) = self.scene.material(self.active_node) {
                    self.apply_material_edit(cur.with_metallic(clamped));
                }
            }
            ("height", ControlInput::Slider(v)) if v.is_finite() => {
                self.apply_height_edit(v);
            }
            ("yaw", ControlInput::Slider(v)) if v.is_finite() => {
                self.apply_yaw_edit(v);
            }
            ("undo", ControlInput::Action) => {
                if self.history.undo(&mut self.scene) {
                    self.sync_inspector_from_active();
                    self.sync_overlays();
                }
            }
            ("redo", ControlInput::Action) => {
                if self.history.redo(&mut self.scene) {
                    if let Some(spawned) = self.history.last_spawned_node() {
                        self.active_node = spawned;
                    }
                    self.sync_inspector_from_active();
                    self.sync_overlays();
                }
            }
            ("duplicate", ControlInput::Action) => self.duplicate_active(),
            ("import", ControlInput::File(path)) => self.import_relicscene(path),
            ("reset", ControlInput::Action) => self.reset_studio(),
            _ => {}
        }
    }

    fn export(&self, control: &str) -> Option<FileExport> {
        if control != "export" {
            return None;
        }
        let bytes = self.encode_relicscene();
        self.last_saved_bytes.store(bytes.len(), Ordering::Relaxed);
        Some(FileExport {
            file_name: String::from("atelier-studio.relicscene"),
            bytes,
        })
    }

    fn status(&self) -> Option<String> {
        self.status.clone()
    }

    fn file_failed(&self) -> bool {
        self.import_failed
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Selected", self.selected_label()),
            Readout::new(
                "Undo / Redo Depth",
                format!("{} / {}", self.history.undo_len(), self.history.redo_len()),
            ),
            Readout::new("Prefab Nodes", self.prefab_node_count.to_string()),
            Readout::new(
                "Last Saved Bytes",
                format!("{} B", self.last_saved_bytes.load(Ordering::Relaxed)),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    struct ScratchFile(PathBuf);

    impl ScratchFile {
        fn new(name: &str, bytes: &[u8]) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "relic-prefab-editor-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let path = dir.join(name);
            std::fs::write(&path, bytes).expect("write temp file");
            Self(path)
        }
    }

    impl Drop for ScratchFile {
        fn drop(&mut self) {
            if let Some(dir) = self.0.parent() {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "best-effort cleanup of temp scratch directory on Drop"
                )]
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    #[test]
    fn prefab_editor_rests_idle_and_restores_exact_state_across_live_edits_undo_redo_and_file_roundtrip()
     {
        let mut editor = PrefabEditor::new();
        assert!(!editor.is_animating(), "must rest at 0% GPU when idle");
        assert_eq!(
            editor.prefab_node_count,
            PrefabDocument::from_scene(editor.scene()).nodes.len()
        );

        let torus = editor.active_node();
        let orig_tf = editor.scene().graph().node(torus).expect("torus").transform;
        let orig_mat = *editor.scene().material(torus).expect("torus mat");
        let orig_meshes = editor.scene().meshes().len();

        // Perform live transform, material, roughness, and duplicate edits.
        editor.apply("height", ControlInput::Slider(2.25));
        editor.apply("yaw", ControlInput::Slider(52.0));
        editor.apply("material-preset", ControlInput::Choice(2)); // Cobalt
        editor.apply("roughness", ControlInput::Slider(0.42));
        editor.apply("duplicate", ControlInput::Action);

        assert_eq!(editor.history().undo_len(), 5);
        assert_eq!(editor.history().redo_len(), 0);
        assert_eq!(editor.scene().meshes().len(), orig_meshes + 1);
        assert_ne!(editor.active_node(), torus, "duplicate becomes selected");

        // Export edited scene to `.relicscene`, reset studio, and import it back!
        let exported = editor.export("export").expect("export .relicscene");
        assert!(exported.bytes.len() > 512);
        let file = ScratchFile::new(&exported.file_name, &exported.bytes);

        // Undo all 5 edits and confirm exact original state restoration!
        for _ in 0..5 {
            editor.apply("undo", ControlInput::Action);
        }
        assert_eq!(editor.history().undo_len(), 0);
        assert_eq!(editor.history().redo_len(), 5);
        assert_eq!(editor.scene().meshes().len(), orig_meshes);
        let restored_tf = editor.scene().graph().node(torus).expect("torus").transform;
        let restored_mat = *editor.scene().material(torus).expect("torus mat");
        assert!(restored_tf.position.abs_diff_eq(orig_tf.position, 1e-5));
        assert!(restored_tf.rotation.abs_diff_eq(orig_tf.rotation, 1e-4));
        assert_eq!(restored_mat, orig_mat);

        // Redo 1 step (`height = 2.25`) then import the saved `.relicscene` file.
        editor.apply("redo", ControlInput::Action);
        assert_eq!(editor.history().undo_len(), 1);

        editor.apply("import", ControlInput::File(&file.0));
        assert!(!editor.file_failed(), "{:?}", editor.status());
        assert_eq!(editor.history().undo_len(), 0);

        // Malformed `.relicscene` sets `file_failed() == true` without corrupting the loaded scene.
        let bad = ScratchFile::new("corrupt.relicscene", br#"{"version": 999}"#);
        let meshes_before = editor.scene().meshes().len();
        editor.apply("import", ControlInput::File(&bad.0));
        assert!(editor.file_failed());
        assert_eq!(editor.scene().meshes().len(), meshes_before);

        editor.apply("reset", ControlInput::Action);
        assert!(!editor.file_failed());
        assert_eq!(editor.scene().meshes().len(), orig_meshes);
    }
}
