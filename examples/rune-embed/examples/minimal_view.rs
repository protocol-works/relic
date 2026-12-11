//! Minimal retained keyed Relic 3D + Rune UI example (`~50` lines, pure domain `AppState`,
//! zero per-frame scene-tree allocations).
//!
//! Run interactively:
//!   `cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view`
//! Capture a full-window PNG snapshot headlessly:
//!   `cargo run --manifest-path examples/rune-embed/Cargo.toml --example minimal_view -- --snap out.png`

use relic_rune::prelude::*;

const ORBS: [(&str, u32, f32, f32); 3] = [
    ("Liquid Gold", 0xffcb52, 1.0, 0.14),
    ("Cobalt Clearcoat", 0x38bdf8, 0.25, 0.18),
    ("Emerald Alloy", 0x34d399, 0.88, 0.20),
];

#[derive(Default)]
struct AppState {
    selected: usize,
}

fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let mut stage = el()
        .w_full()
        .h_full()
        .with_scene3d("main", |v: Scene3d<AppState>| {
            v.orbit(Vec3::new(0.0, 0.05, 0.0), 5.6)
                .init(|cx| {
                    cx.set_environment_preset(EnvPreset::StudioSoftbox)
                        .set_skybox_blur(0.32)
                        .set_directional_light(
                            DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.42), 1.35)
                                .with_cast_shadow(true),
                        );
                    cx.upsert_mesh(
                        "pedestal",
                        CylinderGeometry::new(3.4, 3.6, 0.24, 64),
                        StandardMaterial::obsidian().with_roughness(0.24),
                    )
                    .set_xyz(0.0, -0.78, 0.0);

                    for (i, &(_, hex, metal, rough)) in ORBS.iter().enumerate() {
                        let x = (i as f32 - 1.0) * 1.95;
                        let mat = StandardMaterial::from_hex(hex)
                            .with_metallic(metal)
                            .with_roughness(rough)
                            .with_clearcoat(0.65, 0.10);
                        cx.upsert_mesh(("orb", i), SphereGeometry::new(0.68, 48), mat)
                            .set_xyz(x, 0.12, 0.0);
                    }
                })
                .sync(|s, cx| {
                    let t = cx.time();
                    for i in 0..ORBS.len() {
                        let x = (i as f32 - 1.0) * 1.95;
                        let y = 0.12 + (t * 1.8 + i as f32 * 1.3).sin() * 0.14;
                        if let Some(mut orb) = cx.node(("orb", i)) {
                            orb.set_xyz(x, y, 0.0).set_outlined(s.selected == i);
                        }
                    }
                })
                .on_click(|s, hit| {
                    if let Some(i) = hit.indexed_usize("orb") {
                        s.selected = i;
                    }
                })
        });

    if let Some(badge) = anchor_pin(
        scene_anchor("main", ("orb", s.selected), Vec3::new(0.0, 0.86, 0.0)),
        [-58.0, -28.0],
        |_| {
            row()
                .key("selected-badge")
                .px(10.0)
                .py(4.5)
                .radius(999.0)
                .fill(rune_srgb_color(0x090b10, 0.88))
                .border(1.0, rune_srgb_color(0xffcb52, 0.72))
                .child(
                    text(format!("Selected · {}", ORBS[s.selected].0))
                        .color(rune_srgb_color(0xffe69c, 1.0)),
                )
        },
    ) {
        stage = stage.child(badge);
    }

    stage.child(occlude_orbit(
        row()
            .key("header-pill")
            .absolute(18.0, 18.0)
            .px(12.0)
            .py(7.0)
            .radius(999.0)
            .fill(rune_srgb_color(0x090b10, 0.82))
            .border(1.0, rune_srgb_color(0xffe8af, 0.22))
            .child(
                text("RELIC × RUNE  ·  Click an orb to select · Drag to orbit · Scroll to zoom")
                    .color(rune_srgb_color(0xf1f5f9, 0.95)),
            ),
    ))
}

fn main() {
    App::new(AppSpec::new(
        "Relic × Rune — Minimal Retained 3D View",
        (1280.0, 720.0),
        AppState::default,
        view,
    ))
    .with_relic()
    .run();
}
