//! The render settings overlay: presets, rendering options (MSAA, AA, render scale, compact HDR),
//! tone mapping & exposure, post-processing (Bloom, SSAO + resolution, VBGI, SSR, Contact Shadows,
//! film grain, vignette, GPU particle budget), and diagnostics (Performance/GPU timings HUD and
//! Reset Defaults). Every control applies live across all showcase scenes.

use relic_example_scenes::format_particle_count;
use relic_rune::prelude::*;

use super::hud::{HudLayout, HudPanel, occlude_3d_scrollable};
use super::quality::{
    AntiAliasing, EXPOSURE_MAX, EXPOSURE_MIN, PARTICLE_CAPS, QualityMode, QualityPreset,
    QualitySettings, RENDER_SCALES, SsaoResolution,
};
use super::{
    AppState, font_style, glass_shadow, occlude_3d, postfx_toggle_row, seg_pill, slider_widget,
    ui_color,
};

const CARD_W: f32 = 312.0;
const EXPOSURE_TRACK_W: f32 = 282.0;

impl AppState {
    pub(crate) fn set_tone_mapping(&mut self, tm: ToneMapping) {
        self.postfx_enabled = true;
        self.quality.color.tone_mapping = None;
        self.postfx_config.tone_mapping = tm;
    }

    pub(crate) fn cycle_tone_mapping(&mut self) {
        self.postfx_enabled = true;
        let current = self
            .quality
            .color
            .tone_mapping
            .unwrap_or(self.postfx_config.tone_mapping);
        self.quality.color.tone_mapping = None;
        self.postfx_config.tone_mapping = super::next_tone_mapping(current);
    }

    pub(crate) fn set_exposure_frac(&mut self, frac: f32) {
        self.postfx_enabled = true;
        self.quality.color.exposure = None;
        let f = frac.clamp(0.0, 1.0);
        self.postfx_config.exposure =
            super::MIN_TIER2_EXPOSURE + f * (super::MAX_TIER2_EXPOSURE - super::MIN_TIER2_EXPOSURE);
    }

    pub(crate) fn step_exposure(&mut self, up: bool, fine: bool) {
        self.postfx_enabled = true;
        let base = self
            .quality
            .color
            .exposure
            .unwrap_or(self.postfx_config.exposure);
        self.quality.color.exposure = None;
        let delta = if fine { 0.05 } else { 0.15 };
        let signed = if up { delta } else { -delta };
        self.postfx_config.exposure =
            (base + signed).clamp(super::MIN_TIER2_EXPOSURE, super::MAX_TIER2_EXPOSURE);
    }

    pub(crate) fn set_global_tone_mapping(&mut self, tm: ToneMapping) {
        self.postfx_enabled = true;
        self.quality.color.tone_mapping = Some(tm);
    }

    pub(crate) fn set_global_exposure(&mut self, exposure: f32) {
        self.postfx_enabled = true;
        self.quality.color.exposure = Some(exposure.clamp(EXPOSURE_MIN, EXPOSURE_MAX));
    }

    pub(crate) fn reset_render_settings(&mut self) {
        self.quality.reset_defaults();
        self.postfx_enabled = true;
        self.postfx_config = super::default_postfx_for_scene(self.scene);
        self.apply_quality_to_scenes();
    }
}

fn divider() -> El {
    el().w_full().h(1.0).my(1.0).fill(ui_color(0xffffff, 0.10))
}

fn section_header(label: &str) -> El {
    text(label.to_ascii_uppercase())
        .font(font_style(8.8, 700.0))
        .color(ui_color(0xffcb52, 0.82))
}

fn sub_label(label: &str) -> El {
    text(label)
        .font(font_style(9.6, 560.0))
        .color(ui_color(0x98a1b2, 0.92))
}

/// A compact segmented pill with slightly smaller type so 5-way rows (`Auto|Low|Medium|High|Ultra`)
/// fit cleanly on one row with zero clipping.
fn compact_seg_pill(
    key: &str,
    label: &str,
    active: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(label)
        .grow(1.0)
        .w(0.0)
        .py(4.5)
        .center()
        .radius(7.0)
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
        .hover_fill(ui_color(0xffffff, 0.09))
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(
            text(label)
                .font(font_style(9.6, if active { 650.0 } else { 510.0 }))
                .color(if active {
                    ui_color(0xffe8a3, 1.0)
                } else {
                    ui_color(0xd8dee9, 0.92)
                }),
        )
}

/// A switch for one boolean field on [`QualitySettings`]; flipping it enters manual mode.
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

/// A switch for an `Option<bool>` override on [`QualitySettings`], flipping the currently
/// effective value so scenes that default an effect on can also be switched off cleanly.
fn override_toggle(
    key: &str,
    label: &str,
    detail: &str,
    effective: bool,
    field: fn(&mut QualitySettings) -> &mut Option<bool>,
) -> El {
    postfx_toggle_row(key, label, detail, effective, move |s: &mut AppState| {
        let next = !effective;
        s.edit_quality(|q| *field(q) = Some(next));
    })
}

fn preset_section(s: &AppState, q: QualitySettings) -> El {
    let auto = s.quality.mode() == QualityMode::Auto;
    let mut presets = row().w_full().gap(4.0).child(compact_seg_pill(
        "quality-auto",
        "Auto",
        auto,
        |s: &mut AppState| s.choose_quality(None),
    ));
    for preset in QualityPreset::ALL {
        presets = presets.child(compact_seg_pill(
            &format!("quality-{}", preset.label().to_ascii_lowercase()),
            preset.label(),
            !auto && q.preset() == Some(preset),
            move |s: &mut AppState| s.choose_quality(Some(preset)),
        ));
    }
    col()
        .w_full()
        .gap(5.0)
        .child(section_header("Preset"))
        .child(presets)
}

fn rendering_section(
    q: QualitySettings,
    effective_aa: AntiAliasing,
    effective_taa_upscaling: bool,
    effective_upscale: UpscaleConfig,
) -> El {
    let msaa_row = row()
        .w_full()
        .gap(4.0)
        .child(seg_pill(
            "quality-msaa-1x",
            "1×",
            !q.msaa,
            |s: &mut AppState| s.edit_quality(|q| q.msaa = false),
        ))
        .child(seg_pill(
            "quality-msaa-4x",
            "4×",
            q.msaa,
            |s: &mut AppState| s.edit_quality(|q| q.msaa = true),
        ));

    let mut aa_row = row().w_full().gap(4.0);
    for mode in AntiAliasing::ALL {
        aa_row = aa_row.child(seg_pill(
            &format!("quality-aa-{}", mode.label().to_ascii_lowercase()),
            mode.label(),
            q.postfx && effective_aa == mode,
            move |s: &mut AppState| {
                s.edit_quality(|q| {
                    q.aa = Some(mode);
                    if mode != AntiAliasing::Taa {
                        q.taa_upscaling = false;
                    }
                });
            },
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

    let mut section = col()
        .w_full()
        .gap(5.0)
        .child(section_header("Rendering"))
        .child(sub_label("MSAA"))
        .child(msaa_row)
        .child(sub_label("Anti-Aliasing"))
        .child(aa_row);

    if q.postfx && effective_aa == AntiAliasing::Taa {
        section = section.child(row().w_full().pl(10.0).child(postfx_toggle_row(
            "quality-upscaling",
            "TAA Upscaling",
            "Rebuilds full resolution from render scale",
            effective_taa_upscaling,
            |s: &mut AppState| {
                s.edit_quality(|q| {
                    q.aa = Some(AntiAliasing::Taa);
                    q.taa_upscaling = !q.taa_upscaling;
                    if q.taa_upscaling {
                        q.spatial_upscale = Some(false);
                    }
                });
            },
        )));
    }

    let sgsr_on = q.postfx && effective_upscale.upscales();
    let sharpness = q
        .upscale_sharpness
        .unwrap_or_else(|| {
            if effective_upscale.sharpens() {
                effective_upscale.sanitized_sharpness()
            } else {
                DEFAULT_UPSCALE_SHARPNESS
            }
        })
        .clamp(0.0, 1.0);

    section = section
        .child(sub_label("Render Scale"))
        .child(scales)
        .child(postfx_toggle_row(
            "quality-sgsr",
            "SGSR + RCAS",
            "12-tap edge upscaler & RCAS sharpening",
            sgsr_on,
            move |s: &mut AppState| {
                let next = !sgsr_on;
                s.edit_quality(|q| {
                    q.spatial_upscale = Some(next);
                    if next {
                        q.taa_upscaling = false;
                    }
                });
            },
        ));

    if sgsr_on {
        section = section.child(slider_widget(
            "settings-sharpness",
            "RCAS Sharpness",
            format!("{sharpness:.2}"),
            sharpness,
            EXPOSURE_TRACK_W,
            |s: &mut AppState, frac| {
                s.edit_quality(|q| {
                    q.spatial_upscale = Some(true);
                    q.upscale_sharpness = Some(frac.clamp(0.0, 1.0));
                });
            },
        ));
    }

    section.child(setting_toggle(
        "quality-hdr-compact",
        "Compact HDR",
        "32-bit Rg11b10Ufloat HDR color & bloom",
        q.postfx && q.hdr_compact,
        |q| &mut q.hdr_compact,
    ))
}

fn color_section(effective_tm: ToneMapping, effective_exposure: f32) -> El {
    let tm_pill = |key: &str, label: &str, tm: ToneMapping| {
        seg_pill(key, label, effective_tm == tm, move |s: &mut AppState| {
            s.set_global_tone_mapping(tm);
        })
    };
    let tm_row_1 = row()
        .w_full()
        .gap(4.0)
        .child(tm_pill("settings-tm-aces", "ACES", ToneMapping::Aces))
        .child(tm_pill("settings-tm-agx", "AgX", ToneMapping::AgX))
        .child(tm_pill(
            "settings-tm-pbr-neutral",
            "PBR Neutral",
            ToneMapping::PbrNeutral,
        ));
    let tm_row_2 = row()
        .w_full()
        .gap(4.0)
        .child(tm_pill(
            "settings-tm-reinhard",
            "Reinhard",
            ToneMapping::Reinhard,
        ))
        .child(tm_pill("settings-tm-none", "None", ToneMapping::None));

    let exp_t =
        ((effective_exposure - EXPOSURE_MIN) / (EXPOSURE_MAX - EXPOSURE_MIN)).clamp(0.0, 1.0);
    let exposure_slider = slider_widget(
        "settings-exposure",
        "Exposure",
        format!("{effective_exposure:.2}"),
        exp_t,
        EXPOSURE_TRACK_W,
        |s: &mut AppState, frac| {
            let value = EXPOSURE_MIN + frac.clamp(0.0, 1.0) * (EXPOSURE_MAX - EXPOSURE_MIN);
            s.set_global_exposure(value);
        },
    );

    col()
        .w_full()
        .gap(5.0)
        .child(section_header("Tone Mapping & Color"))
        .child(tm_row_1)
        .child(tm_row_2)
        .child(exposure_slider)
}

fn postfx_section(s: &AppState, q: QualitySettings, effective: Option<PostProcessConfig>) -> El {
    let eff = effective.unwrap_or_default();
    let postfx_on = effective.is_some();
    let ssao_res = SsaoResolution::from_ssao(&eff.ssao);

    let mut ssao_res_row = row().w_full().gap(4.0);
    for res in SsaoResolution::ALL {
        ssao_res_row = ssao_res_row.child(seg_pill(
            &format!("quality-ssao-{}", res.label().to_ascii_lowercase()),
            res.label(),
            postfx_on && eff.ssao.enabled && ssao_res == res,
            move |s: &mut AppState| {
                s.edit_quality(|q| {
                    q.ssao = true;
                    q.ssao_res = Some(res);
                });
            },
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

    col()
        .w_full()
        .gap(5.0)
        .child(section_header("Post-Processing"))
        .child(setting_toggle(
            "quality-postfx",
            "Post-Processing",
            "HDR pipeline, tone mapping & effects",
            q.postfx && s.postfx_enabled,
            |q| &mut q.postfx,
        ))
        .child(setting_toggle(
            "quality-bloom",
            "Bloom",
            "Dual-filter glow around bright highlights",
            postfx_on && eff.bloom.enabled,
            |q| &mut q.bloom,
        ))
        .child(setting_toggle(
            "quality-ssao",
            "SSAO",
            "Screen-space ambient occlusion in crevices",
            postfx_on && eff.ssao.enabled,
            |q| &mut q.ssao,
        ))
        .child(sub_label("SSAO Resolution"))
        .child(ssao_res_row)
        .child(override_toggle(
            "quality-vbgi",
            "VBGI",
            "Visibility-bitmask 1-bounce diffuse GI",
            postfx_on && eff.ssao.enabled && eff.ssao.vbgi,
            |q| &mut q.vbgi,
        ))
        .child(override_toggle(
            "quality-ssr",
            "SSR",
            "Stochastic GGX screen-space reflections",
            postfx_on && eff.ssr.enabled,
            |q| &mut q.ssr,
        ))
        .child(override_toggle(
            "quality-contact-shadows",
            "Contact Shadows",
            "Screen-space micro-shadowing at contacts",
            postfx_on && eff.contact_shadows.enabled,
            |q| &mut q.contact_shadows,
        ))
        .child(postfx_toggle_row(
            "quality-film-grain",
            "Film Grain",
            "Subtle film noise that hides banding",
            postfx_on && s.quality.look.grain,
            |s: &mut AppState| s.quality.look.grain = !s.quality.look.grain,
        ))
        .child(postfx_toggle_row(
            "quality-vignette",
            "Vignette",
            "Gentle falloff toward the frame edges",
            postfx_on && s.quality.look.vignette,
            |s: &mut AppState| s.quality.look.vignette = !s.quality.look.vignette,
        ))
        .child(sub_label("GPU Particles (Physics)"))
        .child(particles)
}

fn diagnostics_section(s: &AppState) -> El {
    let reset_btn = row()
        .key("btn-settings-reset")
        .role("button")
        .label("Reset Defaults")
        .w_full()
        .py(6.5)
        .center()
        .radius(8.0)
        .fill(ui_color(0xffcb52, 0.11))
        .border(1.0, ui_color(0xffcb52, 0.36))
        .hover_fill(ui_color(0xffcb52, 0.20))
        .cursor(Cursor::Pointer)
        .on_press(|s: &mut AppState| s.reset_render_settings())
        .child(
            text("Reset Defaults")
                .font(font_style(10.8, 620.0))
                .color(ui_color(0xffe8a3, 1.0)),
        );

    col()
        .w_full()
        .gap(5.0)
        .child(section_header("Diagnostics"))
        .child(postfx_toggle_row(
            "quality-perf",
            "Performance / GPU Timings",
            "FPS sparkline, draw stats & per-pass ms",
            s.show_perf_overlay,
            |s: &mut AppState| s.show_perf_overlay = !s.show_perf_overlay,
        ))
        .child(reset_btn)
}

/// The render settings overlay card (`"settings-card"`).
pub(crate) fn build_settings_card(s: &AppState, layout: HudLayout) -> El {
    let q = *s.quality.settings();
    let effective = s.active_postfx();
    let eff_cfg = effective.unwrap_or(s.postfx_config);
    let effective_aa = AntiAliasing::from_postfx(&eff_cfg);
    let effective_upscaling = eff_cfg.taa.upscales();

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

    let close_btn = row()
        .key("btn-settings-close")
        .role("button")
        .label("Close settings (Esc)")
        .size(22.0, 22.0)
        .center()
        .radius(6.0)
        .fill(ui_color(0xffffff, 0.06))
        .border(1.0, ui_color(0xffffff, 0.12))
        .hover_fill(ui_color(0xffffff, 0.14))
        .cursor(Cursor::Pointer)
        .on_press(|s: &mut AppState| s.panel = HudPanel::Closed)
        .child(
            text("×")
                .font(font_style(13.0, 600.0))
                .color(ui_color(0xd8dee9, 0.95)),
        );

    let header = col()
        .w_full()
        .gap(3.0)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .center_y()
                .child(
                    text("Render Settings")
                        .font(font_style(13.0, 700.0))
                        .color(ui_color(0xf5f7fa, 1.0))
                        .grow(1.0),
                )
                .child(
                    text(s.quality.label())
                        .key("quality-label")
                        .font(font_style(10.0, 620.0))
                        .color(ui_color(0xffe69c, 1.0)),
                )
                .child(close_btn),
        )
        .child(
            text(device)
                .key("quality-device")
                .wrap()
                .font(font_style(9.4, 460.0))
                .color(ui_color(0x98a1b2, 0.94)),
        );

    let body_content = col()
        .w_full()
        .gap(7.0)
        .child(preset_section(s, q))
        .child(divider())
        .child(rendering_section(
            q,
            effective_aa,
            effective_upscaling,
            eff_cfg.upscale,
        ))
        .child(divider())
        .child(color_section(eff_cfg.tone_mapping, eff_cfg.exposure))
        .child(divider())
        .child(postfx_section(s, q, effective))
        .child(divider())
        .child(diagnostics_section(s));

    let body = if layout == HudLayout::Wide {
        col()
            .key("settings-scroll")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .pr(4.0)
            .scroll(rune::ScrollSpec::default())
            .child(body_content)
    } else {
        body_content
    };

    let mut card = col()
        .key("settings-card")
        .w(CARD_W)
        .px(13.0)
        .py(11.0)
        .gap(7.0)
        .radius(15.0)
        .fill(ui_color(0x0a0c10, 0.88))
        .border(1.0, ui_color(0xffe8af, 0.18))
        .box_shadow(glass_shadow())
        .child(occlude_3d(header))
        .child(divider())
        .child(body);

    if layout == HudLayout::Wide {
        card = card.h_full().min_h(0.0);
    }

    occlude_3d_scrollable(card)
}
