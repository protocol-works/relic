//! Optional OpenXR performance, display refresh rate, color space, visibility mask, SpaceWarp,
//! and composition layer settings extensions.

use std::ptr;

use openxr::sys;

use crate::config::{XrConfig, XrLayerSharpening, XrPerformanceLevel};

/// Optional OpenXR extensions that were available and enabled on this instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ActiveExtensions {
    pub(super) performance_settings: bool,
    pub(super) display_refresh_rate: bool,
    pub(super) color_space: bool,
    pub(super) visibility_mask: bool,
    pub(super) space_warp: bool,
    pub(super) composition_layer_settings: bool,
    pub(super) foveation: bool,
}

/// Enables optional performance, display refresh rate, color space, visibility mask, SpaceWarp,
/// Fixed Foveated Rendering, and composition layer settings extensions when offered by the runtime.
pub(super) fn enable_optional(
    available: &openxr::ExtensionSet,
    enabled: &mut openxr::ExtensionSet,
    want_layer_sharpening: bool,
    config: &XrConfig,
) -> ActiveExtensions {
    let foveation = super::foveation::should_enable_openxr_exts(available, config);
    let active = ActiveExtensions {
        performance_settings: available.ext_performance_settings,
        display_refresh_rate: available.fb_display_refresh_rate,
        color_space: available.fb_color_space,
        visibility_mask: available.khr_visibility_mask,
        space_warp: available.fb_space_warp,
        composition_layer_settings: want_layer_sharpening
            && available.fb_composition_layer_settings,
        foveation,
    };
    enabled.ext_performance_settings = active.performance_settings;
    enabled.fb_display_refresh_rate = active.display_refresh_rate;
    enabled.fb_color_space = active.color_space;
    enabled.khr_visibility_mask = active.visibility_mask;
    enabled.fb_space_warp = active.space_warp;
    enabled.fb_composition_layer_settings = active.composition_layer_settings;
    super::foveation::set_openxr_exts(available, enabled, active.foveation);
    active
}

/// What the runtime calls the filter of `mode`.
pub(super) const fn filter_name(mode: XrLayerSharpening) -> &'static str {
    match mode {
        XrLayerSharpening::Off => "none",
        XrLayerSharpening::Normal => "NORMAL_SHARPENING",
        XrLayerSharpening::Quality => "QUALITY_SHARPENING",
    }
}

/// Builds the `XrCompositionLayerSettingsFB` chain struct enabling the compositor's `requested`
/// sharpening when supported.
///
/// Only a single sharpening flag is set: Meta Horizon OS treats supersampling and sharpening flags
/// as mutually exclusive on a projection layer (`XrCompositionLayerSettingsFB` chains onto
/// `XrCompositionLayerProjection::next`, compatible with `XrCompositionLayerSpaceWarpInfoFB` on
/// `XrCompositionLayerProjectionView::next`).
pub(super) fn layer_sharpening_settings(
    extension_enabled: bool,
    requested: XrLayerSharpening,
) -> Option<sys::CompositionLayerSettingsFB> {
    let layer_flags = match requested {
        XrLayerSharpening::Normal => sys::CompositionLayerSettingsFlagsFB::NORMAL_SHARPENING,
        XrLayerSharpening::Quality => sys::CompositionLayerSettingsFlagsFB::QUALITY_SHARPENING,
        XrLayerSharpening::Off => return None,
    };
    if !extension_enabled {
        return None;
    }
    Some(sys::CompositionLayerSettingsFB {
        ty: sys::CompositionLayerSettingsFB::TYPE,
        next: ptr::null(),
        layer_flags,
    })
}

/// Steps `settings` down one tier (`QUALITY_SHARPENING` -> `NORMAL_SHARPENING` -> `None`) when a
/// runtime rejects the active `XrCompositionLayerSettingsFB` flags during `xrEndFrame`.
///
/// Returns `true` when `settings` was modified so the caller can retry or continue cleanly.
pub(super) fn downgrade_layer_sharpening(
    settings: &mut Option<sys::CompositionLayerSettingsFB>,
) -> bool {
    let Some(curr) = settings else {
        return false;
    };
    if curr.layer_flags == sys::CompositionLayerSettingsFlagsFB::QUALITY_SHARPENING {
        curr.layer_flags = sys::CompositionLayerSettingsFlagsFB::NORMAL_SHARPENING;
        true
    } else {
        *settings = None;
        true
    }
}

/// Whether `err` indicates that the OpenXR runtime rejected composition layer parameters or
/// extension flags (`ERROR_VALIDATION_FAILURE`, `ERROR_LAYER_INVALID`, or
/// `ERROR_FEATURE_UNSUPPORTED`).
#[inline]
pub(super) fn is_recoverable_layer_settings_error(err: sys::Result) -> bool {
    matches!(
        err,
        sys::Result::ERROR_VALIDATION_FAILURE
            | sys::Result::ERROR_LAYER_INVALID
            | sys::Result::ERROR_FEATURE_UNSUPPORTED
    )
}

fn to_raw_perf_level(level: XrPerformanceLevel) -> Option<sys::PerfSettingsLevelEXT> {
    match level {
        XrPerformanceLevel::RuntimeDefault => None,
        XrPerformanceLevel::PowerSavings => Some(sys::PerfSettingsLevelEXT::POWER_SAVINGS),
        XrPerformanceLevel::SustainedLow => Some(sys::PerfSettingsLevelEXT::SUSTAINED_LOW),
        XrPerformanceLevel::SustainedHigh => Some(sys::PerfSettingsLevelEXT::SUSTAINED_HIGH),
        XrPerformanceLevel::Boost => Some(sys::PerfSettingsLevelEXT::BOOST),
    }
}

/// Applies independent `(cpu, gpu)` [`XrPerformanceLevel`] hints to the `CPU` and `GPU` domains via
/// `XR_EXT_performance_settings` when enabled. Domains set to
/// [`XrPerformanceLevel::RuntimeDefault`] are left untouched.
pub(super) fn apply_domain_performance_levels(
    instance: &openxr::Instance,
    session: &openxr::Session<openxr::Vulkan>,
    cpu: XrPerformanceLevel,
    gpu: XrPerformanceLevel,
) {
    let raw_cpu = to_raw_perf_level(cpu);
    let raw_gpu = to_raw_perf_level(gpu);
    if raw_cpu.is_none() && raw_gpu.is_none() {
        return;
    }
    let Some(ext) = instance.exts().ext_performance_settings.as_ref() else {
        return;
    };
    let cpu_res = raw_cpu.map(|level| {
        // SAFETY: `session.as_raw()` is a live `XrSession` created from `instance`, which enabled
        // `XR_EXT_performance_settings` and loaded `perf_settings_set_performance_level`.
        unsafe {
            (ext.perf_settings_set_performance_level)(
                session.as_raw(),
                sys::PerfSettingsDomainEXT::CPU,
                level,
            )
        }
    });
    let gpu_res = raw_gpu.map(|level| {
        // SAFETY: Same live session and loaded function pointer for the GPU domain.
        unsafe {
            (ext.perf_settings_set_performance_level)(
                session.as_raw(),
                sys::PerfSettingsDomainEXT::GPU,
                level,
            )
        }
    });
    eprintln!(
        "relic-xr: XR_EXT_performance_settings cpu={cpu:?} ({cpu_res:?}) gpu={gpu:?} ({gpu_res:?})"
    );
}

/// Picks the supported display refresh rate nearest to `target_hz` (breaking ties toward the
/// higher rate). Returns `None` if `supported` contains no finite positive rates or `target_hz` is
/// not finite/positive.
pub(super) fn pick_nearest_refresh_rate(supported: &[f32], target_hz: f32) -> Option<f32> {
    if !target_hz.is_finite() || target_hz <= 0.0 {
        return None;
    }
    let mut best: Option<(f32, f32)> = None;
    for &rate in supported {
        if !rate.is_finite() || rate <= 0.0 {
            continue;
        }
        let diff = (rate - target_hz).abs();
        let replace = match best {
            None => true,
            Some((best_rate, best_diff)) => {
                diff < best_diff || ((diff - best_diff).abs() <= 1.0e-4 && rate > best_rate)
            }
        };
        if replace {
            best = Some((rate, diff));
        }
    }
    best.map(|(rate, _)| rate)
}

/// Requests the nearest supported display refresh rate to `target_hz` via
/// `XR_FB_display_refresh_rate`, returning the runtime's reported current rate when available.
pub(super) fn configure_refresh_rate(
    session: &openxr::Session<openxr::Vulkan>,
    target_hz: Option<f32>,
) -> Option<f32> {
    let supported = session.enumerate_display_refresh_rates().ok();
    let requested = target_hz.and_then(|target| {
        supported
            .as_deref()
            .and_then(|s| pick_nearest_refresh_rate(s, target))
    });
    let req_res = requested.map(|chosen| session.request_display_refresh_rate(chosen));
    let current = session.get_display_refresh_rate().ok();
    eprintln!(
        "relic-xr: XR_FB_display_refresh_rate supported={supported:?} requested={requested:?} res={req_res:?} current={current:?}"
    );
    current
}

/// Requests `XR_COLOR_SPACE_REC709_FB` (sRGB gamut) via `XR_FB_color_space` when supported so
/// wide-gamut displays such as Quest 3 match Relic's linear-to-sRGB output.
pub(super) fn configure_color_space(session: &openxr::Session<openxr::Vulkan>) {
    if let Ok(spaces) = session.enumerate_color_spaces()
        && spaces.contains(&sys::ColorSpaceFB::REC709)
    {
        let res = session.set_color_space(sys::ColorSpaceFB::REC709);
        eprintln!("relic-xr: XR_FB_color_space REC709 res={res:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_refresh_rate_picks_closest_and_breaks_ties_upward() {
        let quest3 = [72.0, 80.0, 90.0, 120.0];
        assert_eq!(pick_nearest_refresh_rate(&quest3, 90.0), Some(90.0));
        assert_eq!(pick_nearest_refresh_rate(&quest3, 75.0), Some(72.0));
        assert_eq!(pick_nearest_refresh_rate(&quest3, 76.0), Some(80.0));
        assert_eq!(pick_nearest_refresh_rate(&quest3, 85.0), Some(90.0));
        assert_eq!(pick_nearest_refresh_rate(&quest3, 144.0), Some(120.0));
        assert_eq!(pick_nearest_refresh_rate(&[], 90.0), None);
        assert_eq!(
            pick_nearest_refresh_rate(&[0.0, -60.0, f32::NAN], 90.0),
            None
        );
        assert_eq!(pick_nearest_refresh_rate(&quest3, f32::NAN), None);
        assert_eq!(pick_nearest_refresh_rate(&quest3, 0.0), None);
    }

    #[test]
    fn layer_sharpening_sets_one_flag_and_downgrades_cleanly() {
        assert!(layer_sharpening_settings(false, XrLayerSharpening::Quality).is_none());
        assert!(layer_sharpening_settings(true, XrLayerSharpening::Off).is_none());
        let mut cheap = layer_sharpening_settings(true, XrLayerSharpening::Normal);
        assert_eq!(
            cheap.expect("enabled settings").layer_flags,
            sys::CompositionLayerSettingsFlagsFB::NORMAL_SHARPENING
        );
        assert!(downgrade_layer_sharpening(&mut cheap));
        assert!(cheap.is_none());
        let mut settings = layer_sharpening_settings(true, XrLayerSharpening::Quality);
        let s = settings.expect("enabled settings");
        assert_eq!(s.ty, sys::CompositionLayerSettingsFB::TYPE);
        assert_eq!(
            s.layer_flags,
            sys::CompositionLayerSettingsFlagsFB::QUALITY_SHARPENING
        );

        assert!(is_recoverable_layer_settings_error(
            sys::Result::ERROR_VALIDATION_FAILURE
        ));
        assert!(is_recoverable_layer_settings_error(
            sys::Result::ERROR_LAYER_INVALID
        ));
        assert!(is_recoverable_layer_settings_error(
            sys::Result::ERROR_FEATURE_UNSUPPORTED
        ));
        assert!(!is_recoverable_layer_settings_error(
            sys::Result::ERROR_SESSION_LOST
        ));

        assert!(downgrade_layer_sharpening(&mut settings));
        assert_eq!(
            settings.expect("downgraded to normal").layer_flags,
            sys::CompositionLayerSettingsFlagsFB::NORMAL_SHARPENING
        );
        assert!(downgrade_layer_sharpening(&mut settings));
        assert!(settings.is_none());
        assert!(!downgrade_layer_sharpening(&mut settings));
    }
}
