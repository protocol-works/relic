//! The quality pane: presets, the device they were recommended for, a live switch for each
//! [`QualitySettings`] field, and the film grain and vignette switches. Every control takes
//! effect on the next frame.

use relic_example_scenes::format_particle_count;
use relic_rune::prelude::*;

use super::quality::{
    PARTICLE_CAPS, QualityMode, QualityPreset, QualitySettings, RENDER_SCALES, TemporalAa,
};
use super::{
    AppState, font_style, glass_shadow, occlude_3d, postfx_toggle_row, seg_pill, ui_color,
};

const CARD_W: f32 = 276.0;

fn section_label(label: &str) -> El {
    text(label.to_ascii_uppercase())
        .font(font_style(8.6, 660.0))
        .color(ui_color(0x98a1b2, 0.85))
}

/// A switch for one boolean setting; flipping it makes the settings the user's own.
fn setting_toggle(
    key: &str,
    label: &str,
    detail: &str,
    on: bool,
    field: fn(&mut QualitySettings) -> &mut bool,
) -> El {
    postfx_toggle_row(key, label, detail, on, move |s: &mut AppState| {
        s.edit_quality(|q| {
            let value = field(q);
            *value = !*value;
        });
    })
}

/// TAA and temporal upscaling framed as one group, upscaling indented under TAA since it is
/// a way of running TAA (`"quality-temporal"`).
fn temporal_group(postfx: bool, temporal: TemporalAa) -> El {
    col()
        .key("quality-temporal")
        .w_full()
        .gap(4.0)
        .px(5.0)
        .py(5.0)
        .radius(10.0)
        .fill(ui_color(0xffffff, 0.02))
        .border(1.0, ui_color(0xffffff, 0.10))
        .child(section_label("Temporal anti-aliasing"))
        .child(postfx_toggle_row(
            "quality-taa",
            "TAA",
            "Smooths edges and shimmer over frames",
            postfx && temporal.taa(),
            |s: &mut AppState| s.quality.temporal = s.quality.temporal.toggle_taa(),
        ))
        .child(row().w_full().pl(12.0).child(postfx_toggle_row(
            "quality-upscaling",
            "Upscaling",
            "Rebuilds full size from the scale",
            postfx && temporal.upscaling(),
            |s: &mut AppState| s.quality.temporal = s.quality.temporal.toggle_upscaling(),
        )))
}

/// The quality pane (`"settings-card"`).
pub(crate) fn build_settings_card(s: &AppState) -> El {
    let q = *s.quality.settings();
    let temporal = s.quality.temporal;
    let auto = s.quality.mode() == QualityMode::Auto;
    let device = s.quality.profile().map_or_else(
        || "Detecting the device…".to_string(),
        |profile| {
            format!(
                "{} · suggests {}",
                profile.summary(),
                profile.recommended().label()
            )
        },
    );

    let mut presets = row().w_full().gap(4.0).child(seg_pill(
        "quality-auto",
        "Auto",
        auto,
        |s: &mut AppState| s.choose_quality(None),
    ));
    for preset in QualityPreset::ALL {
        presets = presets.child(seg_pill(
            &format!("quality-{}", preset.label().to_ascii_lowercase()),
            preset.label(),
            !auto && q.preset() == Some(preset),
            move |s: &mut AppState| s.choose_quality(Some(preset)),
        ));
    }

    let mut scales = row().w_full().gap(4.0);
    for scale in RENDER_SCALES {
        let percent = (scale * 100.0).round() as u32;
        scales = scales.child(seg_pill(
            &format!("quality-scale-{percent}"),
            &format!("{percent}%"),
            (q.render_scale - scale).abs() < 1e-3,
            move |s: &mut AppState| s.edit_quality(|q| q.render_scale = scale),
        ));
    }

    let mut particles = row().w_full().gap(4.0);
    for cap in PARTICLE_CAPS {
        particles = particles.child(seg_pill(
            &format!("quality-particles-{cap}"),
            &format_particle_count(cap as usize),
            q.particle_cap == cap,
            move |s: &mut AppState| s.edit_quality(|q| q.particle_cap = cap),
        ));
    }

    occlude_3d(
        col()
            .key("settings-card")
            .w(CARD_W)
            .px(13.0)
            .py(11.0)
            .gap(7.0)
            .radius(15.0)
            .fill(ui_color(0x0a0c10, 0.86))
            .border(1.0, ui_color(0xffe8af, 0.18))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("Quality")
                            .font(font_style(13.0, 700.0))
                            .color(ui_color(0xf5f7fa, 1.0))
                            .grow(1.0),
                    )
                    .child(
                        text(s.quality.label())
                            .key("quality-label")
                            .font(font_style(10.5, 620.0))
                            .color(ui_color(0xffe69c, 1.0)),
                    ),
            )
            .child(
                text(device)
                    .key("quality-device")
                    .font(font_style(9.6, 460.0))
                    .color(ui_color(0x98a1b2, 0.94)),
            )
            .child(presets)
            .child(el().w_full().h(1.0).fill(ui_color(0xffffff, 0.10)))
            .child(section_label("Render scale"))
            .child(scales)
            .child(temporal_group(q.postfx, temporal))
            .child(setting_toggle(
                "quality-msaa",
                "4× MSAA",
                "Multisampled edges on the scene pass",
                q.msaa,
                |q| &mut q.msaa,
            ))
            .child(setting_toggle(
                "quality-postfx",
                "Post-processing",
                "HDR, tone mapping and the effects below",
                q.postfx,
                |q| &mut q.postfx,
            ))
            .child(setting_toggle(
                "quality-bloom",
                "Bloom",
                "Glow around bright highlights",
                q.postfx && q.bloom,
                |q| &mut q.bloom,
            ))
            .child(setting_toggle(
                "quality-ssao",
                "Ambient occlusion",
                "Contact shadows in creases (SSAO)",
                q.postfx && q.ssao,
                |q| &mut q.ssao,
            ))
            .child(setting_toggle(
                "quality-fxaa",
                "FXAA",
                "Cheap edge smoothing after tone mapping",
                q.postfx && q.fxaa && !temporal.taa(),
                |q| &mut q.fxaa,
            ))
            .child(postfx_toggle_row(
                "quality-film-grain",
                "Film grain",
                "Fine noise that hides banding",
                q.postfx && s.quality.look.grain,
                |s: &mut AppState| s.quality.look.grain = !s.quality.look.grain,
            ))
            .child(postfx_toggle_row(
                "quality-vignette",
                "Vignette",
                "Darkens the frame toward its edges",
                q.postfx && s.quality.look.vignette,
                |s: &mut AppState| s.quality.look.vignette = !s.quality.look.vignette,
            ))
            .child(section_label("GPU particles (Physics)"))
            .child(particles)
            .child(postfx_toggle_row(
                "quality-perf",
                "Performance overlay",
                "Frame times and draw statistics",
                s.show_perf_overlay,
                |s: &mut AppState| s.show_perf_overlay = !s.show_perf_overlay,
            )),
    )
}
