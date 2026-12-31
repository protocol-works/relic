//! Categorized Scene Picker Overlay: replaces the permanent left sidebar with a centered
//! dark-glass / warm-gold modal grouping all showcase and feature scenes into five categories,
//! with category filter pills, concise subtitles, and keyboard shortcuts (`1`–`9`, `⌘A`–`⌘Z`).

use relic_example_scenes::SceneKind;
use relic_rune::prelude::*;

use super::hud::{HudLayout, HudPanel, occlude_3d_scrollable};
use super::{AppState, font_style, glass_shadow, keycap_pill, occlude_3d, ui_color};

/// Desktop modal card width: comfortably holds two columns of scene cards with keycaps.
const MODAL_W: f32 = 684.0;
/// Maximum desktop modal card height so it stays balanced on tall monitors while still fitting
/// cleanly inside a 768p viewport via `max_h_full()`.
const MODAL_MAX_H: f32 = 636.0;
/// Compact phone panel max width, fitting cleanly inside 360px and 390px viewports with insets.
const COMPACT_MAX_W: f32 = 340.0;

/// Logical category a scene belongs to inside the Scene Picker Overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SceneCategory {
    Showcase,
    Lighting,
    Materials,
    Geometry,
    Systems,
}

impl SceneCategory {
    /// All five categories in display order.
    pub(crate) const ALL: [Self; 5] = [
        Self::Showcase,
        Self::Lighting,
        Self::Materials,
        Self::Geometry,
        Self::Systems,
    ];

    /// Section heading inside the picker.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Showcase => "Showcase",
            Self::Lighting => "Lighting & GI",
            Self::Materials => "Materials & FX",
            Self::Geometry => "Geometry & Scale",
            Self::Systems => "Systems & XR",
        }
    }

    /// Compact label for the top filter pill bar.
    pub(crate) const fn filter_label(self) -> &'static str {
        match self {
            Self::Showcase => "Showcase",
            Self::Lighting => "Lighting",
            Self::Materials => "Materials",
            Self::Geometry => "Geometry",
            Self::Systems => "Systems",
        }
    }

    /// Element key for this category's filter pill.
    pub(crate) const fn filter_key(self) -> &'static str {
        match self {
            Self::Showcase => "scene-filter-showcase",
            Self::Lighting => "scene-filter-lighting",
            Self::Materials => "scene-filter-materials",
            Self::Geometry => "scene-filter-geometry",
            Self::Systems => "scene-filter-systems",
        }
    }
}

/// Active category filter in the Scene Picker Overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SceneFilter {
    #[default]
    All,
    Category(SceneCategory),
}

/// Maps every scene in the catalog to its logical picker category.
pub(crate) fn scene_category(scene: SceneKind) -> SceneCategory {
    match scene {
        SceneKind::Sculpture
        | SceneKind::Materials
        | SceneKind::Tier1Lab
        | SceneKind::Tier2Lab
        | SceneKind::Tier3Studio
        | SceneKind::Tier4Arena => SceneCategory::Showcase,
        SceneKind::Feature(id) => match id.info().id {
            "area-lights" | "light-shafts" | "baked-light" | "vbgi-atmosphere" | "sky-clouds"
            | "wet-reflections" | "lumen-reflections" | "aerial-gtso" | "rain-storm"
            | "dynamic-bounce" | "dust-motes" | "froxel-fog" | "dynamic-gi" | "virtual-shadows"
            | "restir-many-lights" | "cloud-godrays" | "tsr-upscale" | "sdf-shadows"
            | "weather-director" => {
                SceneCategory::Lighting
            }
            "fine-detail" | "surface-detail" | "pbr-papers" | "living-water" | "neon-crt"
            | "grass-meadow" | "dispersion-decals" | "subsurface-sss" | "velvet-strand"
            | "character-shading" | "surface-weathering" | "spectral-materials"
            | "spectral-caustics" | "multilayer-pbr" | "vfx-particles" | "wboit-impostors"
            | "snow-trails" => {
                SceneCategory::Materials
            }
            "primitives" | "geometry" | "text" | "instancing" | "batching" | "terrain-cdlod"
            | "virtual-terrain" | "meshlet-lod" | "meshlet-instanced" | "biome-scatter"
            | "nanite-visbuf" | "gpu-driven-world" | "world-partition" => SceneCategory::Geometry,
            "camera-rigs" | "reflections" | "splats" | "gltf-export" | "audio-pulse"
            | "stereo-xr" | "character-rig" | "character-lab" | "navmesh-crowd"
            | "ragdoll-physics" | "spatial-audio" | "bindless-mdi" | "cine-sequencer"
            | "destruction" | "water-buoyancy" | "prefab-editor" => {
                SceneCategory::Systems
            }
            _ => SceneCategory::Systems,
        },
    }
}

/// Concise 1-line subtitle shown under each scene's title inside the picker.
pub(crate) fn scene_subtitle(scene: SceneKind) -> &'static str {
    match scene {
        SceneKind::Sculpture => "Interactive shatterable metallic relic",
        SceneKind::Materials => "PBR material grid, clearcoat & glass",
        SceneKind::Tier1Lab => "BVH raycasting, lights & shadows",
        SceneKind::Tier2Lab => "HDR bloom, SSAO, TAA & tone mapping",
        SceneKind::Tier3Studio => "3D gizmos, IBL studio & anchors",
        SceneKind::Tier4Arena => "Rigid-body physics & GPU particles",
        SceneKind::Feature(id) => match id.info().id {
            "area-lights" => "LTC rect, disc & tube physical area lights",
            "light-shafts" => "Volumetric crepuscular god-rays",
            "baked-light" => "Directional lightmaps & bounce GI",
            "vbgi-atmosphere" => "1-bounce VBGI, physical sky & LOD",
            "sky-clouds" => "Raymarched volumetric cloudscape",
            "wet-reflections" => "Rain-slicked puddles & stochastic SSR",
            "lumen-reflections" => "Off-screen 3D SDF & Surface Cache reflections",
            "aerial-gtso" => "Bent-normal GTSO & 32³ aerial LUT",
            "rain-storm" => "Depth-occluded rain streaks & puddle ripples",
            "dynamic-bounce" => "1-bounce flashlight & spotlight VPL GI",
            "dust-motes" => "Illuminated Mie-sparkling dust motes in sunbeams",
            "froxel-fog" => "200x112x80 3D froxel volumetric fog & mist banks",
            "dynamic-gi" => "World-space DDGI probes & Chebyshev wall guard",
            "virtual-shadows" => "Demand-paged clipmap virtual shadow maps",
            "restir-many-lights" => "576+ dynamic lanterns in O(1)/px via ReSTIR DI",
            "cloud-godrays" => "Cloud-shadowed froxel god-rays & STBN",
            "tsr-upscale" => "Motion-vector TSR upscaling & HDR RCAS",
            "sdf-shadows" => "3D SDF soft shadows, DFAO & iso-slice",
            "weather-director" => "Dynamic solar arc, monsoon, blizzard & night",
            "fine-detail" => "Micro-normal & parallax relief detail",
            "surface-detail" => "Layered roughness & normal maps",
            "pbr-papers" => "Sheen, anisotropy & iridescence BRDFs",
            "spectral-materials" => "Belcour-Barla Airy thin film & multi-scatter GGX",
            "living-water" => "Animated ocean waves & foliage wind",
            "grass-meadow" => "50K+ Bezier grass blades, wind & trampling",
            "dispersion-decals" => "Spectral glass dispersion & weathering decals",
            "subsurface-sss" => "Separable screen-space subsurface scattering",
            "velvet-strand" => "Dual-lobe anisotropic strand & velvet fuzz",
            "character-shading" => "Marschner R/TT/TRT hair & Snell cornea eyes",
            "surface-weathering" => "Procedural snow, moss, dust & bronze patina",
            "multilayer-pbr" => "4-layer height-blended PBR & DVec3 origin",
            "spectral-caustics" => "GPU spectral photon-splatted rainbow caustics",
            "vfx-particles" => "Flipbook fire, Beer-Lambert lit smoke & sparks",
            "wboit-impostors" => "WBOIT stained glass & octahedral grove",
            "snow-trails" => "Deformable snow berms & crystal micro-glints",
            "neon-crt" => "Emissive ribbons & CRT phosphor pass",
            "primitives" => "Parametric solids & smooth normals",
            "geometry" => "Extrusions, lathes & spline sweeps",
            "text" => "TrueType 3D extruded typography",
            "instancing" => "50K+ GPU-instanced columns & culling",
            "batching" => "Multi-mesh draw-call batching",
            "terrain-cdlod" => "GPU CDLOD clipmap heightfield terrain",
            "virtual-terrain" => "Toroidal clipmap VT, roads & triplanar cliffs",
            "meshlet-lod" => "Nanite-lite meshlet DAG LOD & GPU Hi-Z culling",
            "meshlet-instanced" => "128 instanced meshlets in 1 GPU indirect draw",
            "biome-scatter" => "PCG foliage scatter & octahedral impostor LOD",
            "nanite-visbuf" => "16x16 tile-classified multi-material VisBuffer",
            "gpu-driven-world" => "25K+ props: GPU Hi-Z culling & 1 bindless MDI",
            "world-partition" => "2.4 km cell streaming, DVec3 origin & HLOD",
            "camera-rigs" => "Orbit, map, fly & spring camera rigs",
            "reflections" => "Planar mirror & live portal views",
            "splats" => "3D Gaussian splatting renderer",
            "gltf-export" => "Live scene glTF 2.0 round-trip",
            "audio-pulse" => "Procedural synth & FFT reactive bars",
            "stereo-xr" => "Side-by-side & anaglyph XR stereo",
            "character-rig" => "IK, inertialization, spring cape & DQS skinning",
            "character-lab" => "Procedural SDF creatures, geodesic bind & IK",
            "navmesh-crowd" => "Baked NavMesh, A* funnel & RVO2/ORCA crowd",
            "ragdoll-physics" => "Active PD ragdoll, hit reactions & Foot-IK",
            "spatial-audio" => "Binaural ITD/ILD, BVH occlusion & reverb",
            "bindless-mdi" => "72 unique textures in 1 bindless MDI draw",
            "cine-sequencer" => "3-shot spline camera rail, slow-mo & shake",
            "destruction" => "3D Voronoi fracturing & bond destruction",
            "water-buoyancy" => "2D shallow-water wakes & Archimedes buoyancy",
            "prefab-editor" => ".relicscene prefabs, 3D gizmo & undo/redo",
            _ => id.info().summary,
        },
    }
}

/// Scenes belonging to `category`, in display order.
fn scenes_in_category(category: SceneCategory) -> Vec<SceneKind> {
    if category == SceneCategory::Showcase {
        return SceneKind::ENGINE.to_vec();
    }
    let ordered_ids: &[&str] = match category {
        SceneCategory::Showcase => &[],
        SceneCategory::Lighting => &[
            "area-lights",
            "light-shafts",
            "baked-light",
            "vbgi-atmosphere",
            "sky-clouds",
            "wet-reflections",
            "lumen-reflections",
            "aerial-gtso",
            "rain-storm",
            "dynamic-bounce",
            "dust-motes",
            "froxel-fog",
            "dynamic-gi",
            "virtual-shadows",
            "restir-many-lights",
            "cloud-godrays",
            "tsr-upscale",
            "sdf-shadows",
            "weather-director",
        ],
        SceneCategory::Materials => &[
            "fine-detail",
            "surface-detail",
            "pbr-papers",
            "spectral-materials",
            "living-water",
            "grass-meadow",
            "dispersion-decals",
            "subsurface-sss",
            "velvet-strand",
            "character-shading",
            "surface-weathering",
            "multilayer-pbr",
            "spectral-caustics",
            "vfx-particles",
            "wboit-impostors",
            "snow-trails",
            "neon-crt",
        ],
        SceneCategory::Geometry => &[
            "primitives",
            "geometry",
            "text",
            "instancing",
            "batching",
            "terrain-cdlod",
            "virtual-terrain",
            "meshlet-lod",
            "meshlet-instanced",
            "biome-scatter",
            "nanite-visbuf",
            "gpu-driven-world",
            "world-partition",
        ],
        SceneCategory::Systems => &[
            "camera-rigs",
            "reflections",
            "splats",
            "gltf-export",
            "audio-pulse",
            "stereo-xr",
            "character-rig",
            "character-lab",
            "navmesh-crowd",
            "ragdoll-physics",
            "spatial-audio",
            "bindless-mdi",
            "cine-sequencer",
            "destruction",
            "water-buoyancy",
            "prefab-editor",
        ],
    };
    let mut out = Vec::with_capacity(ordered_ids.len());
    for &id in ordered_ids {
        if let Some(scene) = SceneKind::parse(id) {
            out.push(scene);
        }
    }
    // Include any future scene registered in `FEATURES` that maps to this category.
    for scene in SceneKind::all() {
        if scene_category(scene) == category && !out.contains(&scene) {
            out.push(scene);
        }
    }
    out
}

/// Element key of `scene`'s menu entry (`tab-<name>`).
pub(crate) fn menu_key(scene: SceneKind) -> String {
    format!("tab-{}", scene.name())
}

/// The scene `ev` is the shortcut for: a number key, or Command (Control off macOS) with a
/// letter. A focused text field takes the keys it uses first, so typing and ⌘A / ⌘C in a field
/// never get here; the modifier letters it has no use for do, and with `typing` set they are
/// not shortcuts either, so ⌘B in a field does not leave the scene.
pub(crate) fn shortcut_scene(ev: &KeyEvent, typing: bool) -> Option<SceneKind> {
    match &ev.key {
        Key::Text(key) => key.parse().ok().and_then(SceneKind::from_digit),
        Key::Command(letter) if !typing => SceneKind::from_letter(*letter),
        _ => None,
    }
}

/// Element key of the keycap in `scene`'s menu entry.
fn keycap_key(scene: SceneKind) -> String {
    format!("tab-{}-keycap", scene.name())
}

fn filter_pill(key: &str, label: &str, active: bool, target: SceneFilter) -> El {
    row()
        .key(key)
        .role("button")
        .label(format!("Filter: {label}"))
        .grow(1.0)
        .w(0.0)
        .py(5.0)
        .center()
        .radius(8.0)
        .fill(if active {
            ui_color(0xffcb52, 0.20)
        } else {
            ui_color(0xffffff, 0.04)
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.62)
            } else {
                ui_color(0xffffff, 0.09)
            },
        )
        .hover_fill(if active {
            ui_color(0xffcb52, 0.26)
        } else {
            ui_color(0xffffff, 0.09)
        })
        .cursor(Cursor::Pointer)
        .on_press(move |s: &mut AppState| s.scene_filter = target)
        .child(
            text(label)
                .font(font_style(10.0, if active { 660.0 } else { 520.0 }))
                .color(if active {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xcbd2df, 0.90)
                }),
        )
}

fn filter_bar(active: SceneFilter, compact: bool) -> El {
    if compact {
        let row1 = row()
            .w_full()
            .gap(4.0)
            .child(filter_pill(
                "scene-filter-all",
                "All",
                active == SceneFilter::All,
                SceneFilter::All,
            ))
            .child(filter_pill(
                SceneCategory::Showcase.filter_key(),
                SceneCategory::Showcase.filter_label(),
                active == SceneFilter::Category(SceneCategory::Showcase),
                SceneFilter::Category(SceneCategory::Showcase),
            ))
            .child(filter_pill(
                SceneCategory::Lighting.filter_key(),
                SceneCategory::Lighting.filter_label(),
                active == SceneFilter::Category(SceneCategory::Lighting),
                SceneFilter::Category(SceneCategory::Lighting),
            ));
        let row2 = row()
            .w_full()
            .gap(4.0)
            .child(filter_pill(
                SceneCategory::Materials.filter_key(),
                SceneCategory::Materials.filter_label(),
                active == SceneFilter::Category(SceneCategory::Materials),
                SceneFilter::Category(SceneCategory::Materials),
            ))
            .child(filter_pill(
                SceneCategory::Geometry.filter_key(),
                SceneCategory::Geometry.filter_label(),
                active == SceneFilter::Category(SceneCategory::Geometry),
                SceneFilter::Category(SceneCategory::Geometry),
            ))
            .child(filter_pill(
                SceneCategory::Systems.filter_key(),
                SceneCategory::Systems.filter_label(),
                active == SceneFilter::Category(SceneCategory::Systems),
                SceneFilter::Category(SceneCategory::Systems),
            ));
        col().w_full().gap(4.0).child(row1).child(row2)
    } else {
        let mut bar = row().w_full().gap(5.0).child(filter_pill(
            "scene-filter-all",
            "All",
            active == SceneFilter::All,
            SceneFilter::All,
        ));
        for cat in SceneCategory::ALL {
            bar = bar.child(filter_pill(
                cat.filter_key(),
                cat.filter_label(),
                active == SceneFilter::Category(cat),
                SceneFilter::Category(cat),
            ));
        }
        bar
    }
}

fn category_header(category: SceneCategory, count: usize) -> El {
    row()
        .w_full()
        .gap(7.0)
        .center_y()
        .pt(4.0)
        .pb(2.0)
        .child(
            text(category.label().to_ascii_uppercase())
                .font(font_style(9.0, 700.0))
                .color(ui_color(0xffcb52, 0.88)),
        )
        .child(
            row()
                .px(6.0)
                .py(1.2)
                .radius(999.0)
                .fill(ui_color(0xffcb52, 0.14))
                .border(1.0, ui_color(0xffcb52, 0.30))
                .child(
                    text(count.to_string())
                        .font(font_style(8.6, 660.0))
                        .color(ui_color(0xffe8a3, 0.95)),
                ),
        )
        .child(el().grow(1.0).h(1.0).fill(ui_color(0xffffff, 0.08)))
}

fn scene_card_item(scene: SceneKind, active: bool, layout: HudLayout, mac: bool) -> El {
    let compact = layout == HudLayout::Compact;
    let label = scene.label();
    let subtitle = scene_subtitle(scene);
    let shortcut = scene.shortcut().map(|s| s.label(mac));
    let title_ink = if active {
        ui_color(0xffe8a3, 1.0)
    } else {
        ui_color(0xf0f3f8, 0.96)
    };
    let sub_ink = if active {
        ui_color(0xe6d4a4, 0.88)
    } else {
        ui_color(0x98a1b2, 0.88)
    };

    let mut top = row().w_full().gap(6.0).center_y();
    if active {
        top = top.child(
            el().size(6.0, 6.0)
                .radius(3.0)
                .fill(ui_color(0xffcb52, 1.0)),
        );
    }
    top = top.child(
        text(label)
            .font(font_style(
                if compact { 12.2 } else { 11.6 },
                if active { 660.0 } else { 580.0 },
            ))
            .color(title_ink)
            .grow(1.0),
    );
    if let Some(shortcut) = shortcut.as_deref().filter(|_| !compact) {
        top = top.child(keycap_pill(shortcut, active).key(keycap_key(scene)));
    }

    let mut card = col()
        .key(menu_key(scene))
        .role("button")
        .label(match &shortcut {
            Some(shortcut) => format!("{label} ({shortcut}) — {subtitle}"),
            None => format!("{label} — {subtitle}"),
        })
        .px(if compact { 11.0 } else { 10.5 })
        .py(if compact { 8.5 } else { 7.5 })
        .gap(3.0)
        .radius(10.0)
        .fill(if active {
            ui_color(0xffcb52, 0.17)
        } else {
            ui_color(0xffffff, 0.035)
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.62)
            } else {
                ui_color(0xffffff, 0.08)
            },
        )
        .hover_fill(if active {
            ui_color(0xffcb52, 0.25)
        } else {
            ui_color(0xffffff, 0.085)
        })
        .cursor(Cursor::Pointer)
        .on_press(move |s: &mut AppState| {
            s.set_scene(scene);
            s.panel = HudPanel::Closed;
        })
        .child(top)
        .child(
            text(subtitle)
                .font(font_style(if compact { 10.2 } else { 9.5 }, 440.0))
                .color(sub_ink),
        );

    if compact {
        card = card.w_full();
    } else {
        card = card.grow(1.0).w(0.0);
    }
    card
}

/// The categorized Scene Picker card (`"scene-menu"`). On desktop, [`build_scene_picker_overlay`]
/// wraps this inside a centered dark-glass backdrop; on compact phones, `compact_hud` mounts it
/// inside the scrollable panel region.
pub(crate) fn build_scene_menu(s: &AppState, layout: HudLayout) -> El {
    scene_menu(s, layout, cfg!(target_os = "macos"))
}

/// Full-window centered Scene Picker Overlay for desktop (`HudLayout::Wide`): clicking the dark
/// backdrop or pressing `Esc` / `Tab` closes it, while the inner card scrolls cleanly without
/// zooming the 3D viewport.
pub(crate) fn build_scene_picker_overlay(s: &AppState, insets: [f32; 4]) -> El {
    scene_picker_overlay(s, insets, cfg!(target_os = "macos"))
}

fn scene_picker_overlay(s: &AppState, insets: [f32; 4], mac: bool) -> El {
    let [top, right, bottom, left] = insets;
    let open = s.panel == HudPanel::Scenes;
    let eased = s.scene_picker_anim.eased();
    let alpha = if open { eased.max(0.08) } else { eased };
    let slide_y = (1.0 - alpha) * 14.0;

    let backdrop = occlude_3d(
        el().key("scene-picker-backdrop")
            .role("button")
            .label("Close scene picker")
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .fill(ui_color(0x04060a, 0.56 * alpha))
            .on_press(|s: &mut AppState| s.panel = HudPanel::Closed),
    );
    let mut modal = scene_menu(s, HudLayout::Wide, mac);
    if alpha < 0.999 {
        modal = modal.opacity(alpha);
    }
    let modal_layer = row()
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .pt(56.0 + top + slide_y)
        .pb(64.0 + bottom)
        .pl(24.0 + left)
        .pr(24.0 + right)
        .center()
        .child(modal);

    el().key("scene-picker-overlay")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(backdrop)
        .child(modal_layer)
}

/// [`build_scene_menu`] with the keycaps of a Mac (`mac`) or of any other platform.
fn scene_menu(s: &AppState, layout: HudLayout, mac: bool) -> El {
    let compact = layout == HudLayout::Compact;
    let total_scenes = SceneKind::all().count();

    let close_btn = row()
        .key("btn-scenes-close")
        .role("button")
        .label("Close scene picker (Esc)")
        .size(24.0, 24.0)
        .center()
        .radius(7.0)
        .fill(ui_color(0xffffff, 0.06))
        .border(1.0, ui_color(0xffffff, 0.12))
        .hover_fill(ui_color(0xffffff, 0.14))
        .cursor(Cursor::Pointer)
        .on_press(|s: &mut AppState| s.panel = HudPanel::Closed)
        .child(
            text("×")
                .font(font_style(13.5, 600.0))
                .color(ui_color(0xd8dee9, 0.95)),
        );

    let mut title_row = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(
            text("Scene Catalog")
                .font(font_style(if compact { 13.0 } else { 14.2 }, 700.0))
                .color(ui_color(0xf5f7fa, 1.0)),
        )
        .child(
            row()
                .px(7.5)
                .py(2.0)
                .radius(999.0)
                .fill(ui_color(0xffcb52, 0.14))
                .border(1.0, ui_color(0xffcb52, 0.32))
                .child(
                    text(format!("{total_scenes} scenes"))
                        .font(font_style(9.4, 620.0))
                        .color(ui_color(0xffe69c, 1.0)),
                ),
        )
        .child(el().grow(1.0));
    if !compact {
        title_row = title_row.child(keycap_pill("Tab", false));
    }
    title_row = title_row.child(close_btn);

    let header = col()
        .w_full()
        .gap(8.0)
        .child(title_row)
        .child(filter_bar(s.scene_filter, compact));

    let categories: Vec<SceneCategory> = match s.scene_filter {
        SceneFilter::All => SceneCategory::ALL.to_vec(),
        SceneFilter::Category(cat) => vec![cat],
    };

    let mut sections = col().w_full().gap(if compact { 8.0 } else { 10.0 });
    for cat in categories {
        let scenes = scenes_in_category(cat);
        let mut section = col()
            .w_full()
            .gap(if compact { 5.0 } else { 6.0 })
            .child(category_header(cat, scenes.len()));
        if compact {
            for scene in scenes {
                section = section.child(scene_card_item(scene, s.scene == scene, layout, mac));
            }
        } else {
            for pair in scenes.chunks(2) {
                let mut grid_row = row().w_full().gap(7.0);
                for &scene in pair {
                    grid_row =
                        grid_row.child(scene_card_item(scene, s.scene == scene, layout, mac));
                }
                if pair.len() == 1 {
                    grid_row = grid_row.child(el().grow(1.0).w(0.0));
                }
                section = section.child(grid_row);
            }
        }
        sections = sections.child(section);
    }

    let body = if compact {
        sections
    } else {
        col()
            .key("scene-picker-scroll")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .pr(4.0)
            .scroll(rune::ScrollSpec::default())
            .child(sections)
    };

    let divider = el().w_full().h(1.0).fill(ui_color(0xffffff, 0.10));

    let mut card = col()
        .key("scene-menu")
        .px(if compact { 12.0 } else { 16.0 })
        .py(if compact { 11.0 } else { 14.0 })
        .gap(10.0)
        .radius(16.0)
        .fill(ui_color(0x0a0c10, 0.92))
        .border(1.0, ui_color(0xffe8af, 0.22))
        .box_shadow(glass_shadow())
        .child(occlude_3d(header))
        .child(divider)
        .child(body);

    card = if compact {
        card.w_full().max_w(COMPACT_MAX_W)
    } else {
        card.w(MODAL_W).h_full().max_h(MODAL_MAX_H).min_h(0.0)
    };

    occlude_3d_scrollable(card)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    type View = fn(&AppState, &mut Cx<AppState>) -> El;

    fn mac_overlay(s: &AppState, _: &mut Cx<AppState>) -> El {
        scene_picker_overlay(s, [0.0; 4], true)
    }

    fn other_overlay(s: &AppState, _: &mut Cx<AppState>) -> El {
        scene_picker_overlay(s, [0.0; 4], false)
    }

    #[test]
    fn every_scene_has_a_category_and_concise_subtitle() {
        let all: Vec<_> = SceneKind::all().collect();
        let mut grouped = Vec::new();
        for cat in SceneCategory::ALL {
            let items = scenes_in_category(cat);
            assert!(!items.is_empty(), "{cat:?} must not be empty");
            grouped.extend(items);
        }
        assert_eq!(
            grouped.len(),
            all.len(),
            "every catalog scene must appear exactly once across the 5 categories"
        );
        for scene in all {
            assert!(
                grouped.contains(&scene),
                "{scene:?} is missing from the categorized picker"
            );
            let sub = scene_subtitle(scene);
            assert!(
                !sub.is_empty() && sub.len() <= 48,
                "{scene:?} subtitle should be concise (got {} chars: {sub:?})",
                sub.len()
            );
        }
        assert_eq!(scenes_in_category(SceneCategory::Showcase).len(), 6);
        assert_eq!(scenes_in_category(SceneCategory::Lighting).len(), 19);
        assert_eq!(scenes_in_category(SceneCategory::Materials).len(), 17);
        assert_eq!(scenes_in_category(SceneCategory::Geometry).len(), 13);
        assert_eq!(scenes_in_category(SceneCategory::Systems).len(), 16);
    }

    #[test]
    fn every_desktop_entry_keeps_its_label_and_keycap_inside_the_modal() {
        let views: [(bool, View); 2] = [(true, mac_overlay), (false, other_overlay)];
        for (mac, view) in views {
            let env = Env {
                system_dark: true,
                scale: 2.0,
            };
            let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
            rt.frame(0.0);
            let ([menu_x, _, menu_w, _], _) = rt.presented("scene-menu").expect("the modal");
            assert!((menu_w - MODAL_W).abs() < 1.0);
            for scene in SceneKind::all() {
                let ([row_x, _, row_w, _], _) =
                    rt.presented(&menu_key(scene)).expect("an entry per scene");
                assert!(
                    row_x >= menu_x && row_x + row_w <= menu_x + menu_w + 0.5,
                    "{scene:?}'s card stays inside the modal (mac: {mac})"
                );
                let Some(([cap_x, _, cap_w, _], _)) = rt.presented(&keycap_key(scene)) else {
                    continue;
                };
                assert!(
                    cap_x + cap_w <= row_x + row_w + 0.5,
                    "{scene:?}'s keycap ends at {} past its card's {} (mac: {mac})",
                    cap_x + cap_w,
                    row_x + row_w
                );
            }
        }
    }
}
