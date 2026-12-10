//! `geometry_video` — Zero-Compute 2D-DCT + Closed-Loop DPCM Geometry Video & Bicubic `VatMesh`
//! showcase (`wgpu::Features::empty()`, retained keyed `Scene`, CSM shadows, live DCT cutoff, & 3D PiP).
//!
//! Run interactively:
//!   `cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video`
//! Headless low- vs full-frequency DCT comparison snapshots:
//!   `cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --scene cutoff-low --snap target/vat-low.png --at 2.0`
//!   `cargo run --manifest-path examples/rune-embed/Cargo.toml --example geometry_video -- --scene cutoff-full --snap target/vat-full.png --at 2.0`

#![forbid(unsafe_code)]

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::{Arc, OnceLock};

use relic_rune::prelude::*;
use rune::{Drag, Phase, Tx};

const COLS: u32 = 48;
const ROWS: u32 = 32;
const FRAMES: usize = 120;
const FPS: f32 = 30.0;
const BANNERS: [(&str, [f32; 3], f32); 5] = [
    ("Imperial Velvet #1", [-3.35, 1.18, -1.10], 0.16),
    ("Imperial Velvet #2", [-1.35, 1.18, -0.45], 0.08),
    ("Hero Tapestry #3", [0.65, 1.24, 0.22], -0.04),
    ("Imperial Velvet #4", [2.65, 1.18, -0.45], -0.14),
    ("Imperial Velvet #5", [1.65, 1.18, -1.95], -0.10),
];

struct CodecAsset {
    video: Arc<GeometryVideo>,
    rgv_bytes: usize,
}

fn codec_asset() -> &'static CodecAsset {
    static ASSET: OnceLock<CodecAsset> = OnceLock::new();
    ASSET.get_or_init(|| {
        let mut frames = Vec::with_capacity(FRAMES);
        for f in 0..FRAMES {
            let phase = (f as f32 / FRAMES as f32) * TAU;
            let mut grid = Vec::with_capacity((COLS * ROWS) as usize);
            for r in 0..ROWS {
                let v = r as f32 / (ROWS - 1) as f32;
                for c in 0..COLS {
                    let u = c as f32 / (COLS - 1) as f32;
                    let pin = u.powf(0.85);
                    let swell =
                        0.34 * (u * 1.15 * TAU - phase).sin() * (0.65 + 0.35 * (v * PI).sin());
                    let folds = 0.17 * (u * 2.8 * TAU + v * 1.7 * PI - 2.0 * phase).sin();
                    let pleats = 0.085 * u * (u * 6.2 * TAU - v * 3.6 * PI - 3.0 * phase).cos();
                    let z = pin * (swell + folds + pleats);
                    let x = u * 2.05 - 0.09 * z * z;
                    let sag = 0.13 * pin * (1.0 - (2.0 * v - 1.0).powi(2));
                    let y =
                        (0.5 - v) * 1.42 - sag + 0.03 * pin * (u * 4.0 * TAU - 2.0 * phase).sin();
                    grid.push(Vec3::new(x, y, z));
                }
            }
            frames.push(grid);
        }
        let cfg = GeometryVideoConfig::new()
            .with_fps(FPS)
            .with_keyframe_interval(30)
            .with_quant_step(1.0 / 1024.0)
            .with_looping(true);
        let Some(video) = GeometryVideo::encode(COLS, ROWS, &frames, cfg).ok() else {
            std::process::exit(1);
        };
        let rgv_bytes = video.to_bytes().len();
        CodecAsset {
            video: Arc::new(video),
            rgv_bytes,
        }
    })
}

struct AppState {
    selected: usize,
    cutoff: f32,
    subdivision: u32,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            selected: 2,
            cutoff: 1.0,
            subdivision: 2,
        }
    }
}

fn scene_cutoff_low(s: &mut AppState) {
    s.cutoff = 0.05;
}

fn scene_cutoff_full(s: &mut AppState) {
    s.cutoff = 1.0;
}

fn init_3d_scene(cx: &mut Cx3d<'_>) {
    let video = &codec_asset().video;
    let floor_tex = cx.texture_with("floor-checker", || {
        Texture2D::checkerboard(256, 16, 0x222733, 0x12151c)
    });
    let rgb_tex = cx.dynamic_texture("pip-rgb", video.decode_rgb_preview_texture(0.0, 1.0));
    let spec_tex = cx.dynamic_texture("pip-spectrum", video.decode_spectrum_texture(0, 1.0));

    let shared_velvet = PhysicalMaterial::velvet(0xb91c4a, 0xffd1dc, 0.34).with_roughness(0.52);
    let pole_gold = StandardMaterial::gold().with_roughness(0.20);
    let plinth_mat = StandardMaterial::obsidian().with_roughness(0.28);

    cx.set_background(0x07090e)
        .set_environment_preset(EnvPreset::StudioSoftbox)
        .set_skybox_blur(0.30)
        .set_directional_light(
            DirectionalLight::new(Vec3::new(-0.52, 0.84, 0.48), 1.55)
                .with_cast_shadow(true)
                .with_csm(3, 28.0),
        );
    cx.add_point_light(PointLight::new(
        Vec3::new(4.4, 2.8, -2.5),
        0x38bdf8,
        5.5,
        16.0,
    ));

    cx.upsert_mesh(
        "floor",
        PlaneGeometry::new(18.0, 14.0),
        StandardMaterial::from_hex(0xd8dee9)
            .with_roughness(0.76)
            .with_metallic(0.08)
            .with_albedo_map(floor_tex)
            .with_uv_scale(5.0, 4.0),
    )
    .set_xyz(0.5, -0.92, -0.4);

    for (i, &(_, pos, yaw)) in BANNERS.iter().enumerate() {
        cx.upsert_group(
            ("banner-rig", i),
            Transform::from_xyz(pos[0], pos[1], pos[2]).with_rotation(Quat::from_rotation_y(yaw)),
        );
        cx.upsert_mesh_in(
            ("banner-rig", i),
            ("pole", i),
            CylinderGeometry::uniform(0.045, 2.85, 20),
            pole_gold,
        )
        .set_xyz(-0.04, -0.68, 0.0);
        cx.upsert_mesh_in(
            ("banner-rig", i),
            ("finial", i),
            SphereGeometry::new(0.095, 20),
            pole_gold,
        )
        .set_xyz(-0.04, 0.78, 0.0);
        cx.upsert_vat_mesh_in(
            ("banner-rig", i),
            ("cloth", i),
            Arc::clone(video),
            shared_velvet,
        );
    }

    // 3D Picture-in-Picture dual monitor console displaying live RGB=(X,Y,Z) VAT & 2D-DCT spectrum.
    let pip_mat = |tex| {
        StandardMaterial::from_hex(0xffffff)
            .with_albedo_map(tex)
            .with_emissive(0.85)
            .with_emissive_map(tex)
            .with_roughness(0.35)
    };
    cx.upsert_group(
        "pip-console",
        Transform::from_xyz(2.05, 0.04, 1.85).with_rotation(Quat::from_rotation_y(-0.44)),
    );
    cx.upsert_mesh_in(
        "pip-console",
        "pip-frame",
        BoxGeometry::new(2.42, 0.92, 0.09),
        plinth_mat,
    );
    cx.upsert_mesh_in(
        "pip-console",
        "pip-rgb-quad",
        PlaneGeometry::new(1.04, 0.69),
        pip_mat(rgb_tex),
    )
    .set_xyz(-0.56, 0.03, 0.055)
    .set_rotation(Quat::from_rotation_x(FRAC_PI_2));
    cx.upsert_mesh_in(
        "pip-console",
        "pip-spec-quad",
        PlaneGeometry::new(1.04, 0.69),
        pip_mat(spec_tex),
    )
    .set_xyz(0.56, 0.03, 0.055)
    .set_rotation(Quat::from_rotation_x(FRAC_PI_2));
}

fn sync_3d_scene(s: &AppState, cx: &mut Cx3d<'_>) {
    let t = cx.time();
    let video = &codec_asset().video;
    let frame_idx = ((t * video.fps()).rem_euclid(video.frame_count() as f32)) as usize;

    // Replace both PiP monitor textures in place (reusing the TextureIds bound during `init_3d_scene`).
    let _ = cx.dynamic_texture("pip-rgb", video.decode_rgb_preview_texture(t, s.cutoff));
    let _ = cx.dynamic_texture(
        "pip-spectrum",
        video.decode_spectrum_texture(frame_idx, s.cutoff),
    );

    // Update only the 5 cloth banners in place (floor, poles, finials, console stay untouched!).
    for i in 0..BANNERS.len() {
        if let Some(mut cloth) = cx.node(("cloth", i)) {
            cloth
                .set_vat_time(t)
                .set_vat_frequency_cutoff(s.cutoff)
                .set_vat_subdivision(s.subdivision)
                .set_outlined(s.selected == i);
        }
    }
}

fn stat_row(label: &str, value: String, accent: bool) -> El {
    row()
        .w_full()
        .center_y()
        .child(text(label).color(rune_srgb_color(0x94a3b8, 0.95)).grow(1.0))
        .child(text(value).color(if accent {
            rune_srgb_color(0xffcb52, 1.0)
        } else {
            rune_srgb_color(0xf1f5f9, 0.96)
        }))
}

fn pill_btn(
    key: impl Into<String>,
    label: &str,
    active: bool,
    on_press: impl Fn(&mut AppState) + 'static,
) -> El {
    row()
        .key(key.into())
        .grow(1.0)
        .py(5.0)
        .center()
        .radius(7.0)
        .cursor(Cursor::Pointer)
        .fill(if active {
            rune_srgb_color(0xffcb52, 0.22)
        } else {
            rune_srgb_color(0xffffff, 0.06)
        })
        .border(
            1.0,
            if active {
                rune_srgb_color(0xffcb52, 0.75)
            } else {
                rune_srgb_color(0xffffff, 0.12)
            },
        )
        .on_press(on_press)
        .child(text(label).color(if active {
            rune_srgb_color(0xffe69c, 1.0)
        } else {
            rune_srgb_color(0xe2e8f0, 0.90)
        }))
}

fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let asset = codec_asset();
    let v = &asset.video;
    let raw_kb = v.raw_fp32_bytes() as f32 / 1024.0;
    let rgv_kb = asset.rgv_bytes as f32 / 1024.0;
    let ratio = v.raw_fp32_bytes() as f32 / asset.rgv_bytes.max(1) as f32;
    let zero_pct = v.zero_coefficient_ratio() * 100.0;
    let kept_u = ((COLS - 1) as f32 * s.cutoff).floor() as u32 + 1;
    let kept_v = ((ROWS - 1) as f32 * s.cutoff).floor() as u32 + 1;
    let pct = (s.cutoff * 100.0).round() as u32;
    let track_w = 290.0_f32;
    let frac = ((s.cutoff - 0.05) / 0.95).clamp(0.0, 1.0);

    let mut stage = el()
        .w_full()
        .h_full()
        .with_scene3d("main", |v: Scene3d<AppState>| {
            v.orbit(Vec3::new(0.45, 0.35, -0.20), 7.6)
                .post_processing(Some(
                    PostProcessConfig::default().with_outline(OutlineConfig::gold(2.6)),
                ))
                .init(init_3d_scene)
                .sync(sync_3d_scene)
                .on_click(|st, hit| {
                    if let Some(i) = hit.indexed_usize("cloth") {
                        st.selected = i;
                    }
                })
        });

    if let Some(pin) = anchor_pin(
        scene_anchor("main", ("finial", s.selected), Vec3::new(0.0, 0.22, 0.0)),
        [-76.0, -26.0],
        |_| {
            row()
                .key("selected-banner-pin")
                .px(10.0)
                .py(4.0)
                .radius(999.0)
                .fill(rune_srgb_color(0x090b10, 0.88))
                .border(1.0, rune_srgb_color(0xffcb52, 0.72))
                .child(
                    text(format!(
                        "{} · {}× bicubic",
                        BANNERS[s.selected].0, s.subdivision
                    ))
                    .color(rune_srgb_color(0xffe69c, 1.0)),
                )
        },
    ) {
        stage = stage.child(pin);
    }

    if let Some(pip_pin) = anchor_pin(
        scene_anchor("main", "pip-console", Vec3::new(0.0, 0.58, 0.0)),
        [-138.0, -24.0],
        |_| {
            row()
                .key("pip-console-pin")
                .px(10.0)
                .py(3.5)
                .radius(999.0)
                .fill(rune_srgb_color(0x090b10, 0.86))
                .border(1.0, rune_srgb_color(0x38bdf8, 0.55))
                .child(
                    text("Live 3D PiP · RGB=(X,Y,Z) & 2D-DCT Spectrum")
                        .color(rune_srgb_color(0xbae6fd, 0.98)),
                )
        },
    ) {
        stage = stage.child(pip_pin);
    }

    let hud = occlude_orbit(
        col()
            .key("gv-hud-card")
            .absolute(18.0, 18.0)
            .w(322.0)
            .px(16.0)
            .py(14.0)
            .gap(10.0)
            .radius(14.0)
            .fill(rune_srgb_color(0x090b10, 0.86))
            .border(1.0, rune_srgb_color(0xffcb52, 0.28))
            .child(
                text("2D-DCT Geometry Video · Bicubic VAT").color(rune_srgb_color(0xffe69c, 1.0)),
            )
            .child(
                text("Zero-compute 16-bit VAT · Catmull-Rom bicubic")
                    .color(rune_srgb_color(0x94a3b8, 0.92)),
            )
            .child(stat_row(
                "Stream Grid",
                format!("{COLS}×{ROWS} · {FRAMES}f @ {FPS:.0}fps"),
                false,
            ))
            .child(stat_row(
                "Raw FP32 Mesh Stream",
                format!("{raw_kb:.0} KiB"),
                false,
            ))
            .child(stat_row(
                "2D-DCT + DPCM (.rgv)",
                format!("{rgv_kb:.1} KiB"),
                true,
            ))
            .child(stat_row("Compression Ratio", format!("{ratio:.1}×"), true))
            .child(stat_row(
                "Zeroed DCT Coeffs",
                format!("{zero_pct:.1}%"),
                false,
            ))
            .child(stat_row(
                "Active DCT Window",
                format!("{kept_u}×{kept_v} modes ({pct}%)"),
                true,
            ))
            .child(
                el().key("cutoff-slider")
                    .w(track_w)
                    .h(18.0)
                    .cursor(Cursor::Pointer)
                    .on_drag(move |st: &mut AppState, d: &mut Drag, _tx: &mut Tx| {
                        if matches!(d.phase, Phase::Down | Phase::Move | Phase::Up) && d.w > 1.0 {
                            st.cutoff = 0.05 + 0.95 * (d.x / d.w).clamp(0.0, 1.0);
                        }
                    })
                    .child(
                        el().absolute(0.0, 6.5)
                            .w(track_w)
                            .h(5.0)
                            .radius(2.5)
                            .fill(rune_srgb_color(0xffffff, 0.14)),
                    )
                    .child(
                        el().absolute(0.0, 6.5)
                            .w((track_w * frac).max(4.0))
                            .h(5.0)
                            .radius(2.5)
                            .fill(rune_srgb_color(0xffcb52, 1.0)),
                    )
                    .child(
                        el().absolute((track_w * frac - 6.5).clamp(0.0, track_w - 13.0), 2.5)
                            .size(13.0, 13.0)
                            .radius(6.5)
                            .fill(rune_srgb_color(0xfff4d2, 1.0))
                            .border(2.0, rune_srgb_color(0xffcb52, 1.0)),
                    ),
            )
            .child(
                row()
                    .w_full()
                    .gap(6.0)
                    .child(pill_btn("cut-5", "5%", pct <= 6, |st| st.cutoff = 0.05))
                    .child(pill_btn("cut-15", "15%", (13..=18).contains(&pct), |st| {
                        st.cutoff = 0.15
                    }))
                    .child(pill_btn("cut-40", "40%", (36..=45).contains(&pct), |st| {
                        st.cutoff = 0.40
                    }))
                    .child(pill_btn("cut-100", "100%", pct >= 98, |st| st.cutoff = 1.0)),
            )
            .child(
                row()
                    .w_full()
                    .gap(6.0)
                    .child(pill_btn("sub-1", "1× Grid", s.subdivision == 1, |st| {
                        st.subdivision = 1
                    }))
                    .child(pill_btn("sub-2", "2× Bicubic", s.subdivision == 2, |st| {
                        st.subdivision = 2
                    }))
                    .child(pill_btn("sub-4", "4× Bicubic", s.subdivision == 4, |st| {
                        st.subdivision = 4
                    })),
            ),
    );

    stage.child(hud)
}

fn main() {
    let spec = AppSpec::<AppState> {
        scenes: &[
            ("cutoff-low", scene_cutoff_low),
            ("cutoff-full", scene_cutoff_full),
        ],
        ..AppSpec::new(
            "Relic × Rune — 2D-DCT Geometry Video & Zero-Compute Bicubic VAT",
            (1360.0, 768.0),
            AppState::default,
            view,
        )
    };
    App::new(spec).with_relic().run();
}
