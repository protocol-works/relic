use std::f32::consts::{FRAC_PI_2, TAU};

use glam::Vec3;

use crate::{BoxGeometry, Mesh, Scene, StandardMaterial};

use super::{
    EvaluatedEnvironment, LightingPhase, WeatherPreset, WeatherState, WorldEnvironmentDirector,
    kelvin_to_linear_rgb,
};

#[test]
fn physical_solar_arc_traces_night_dawn_zenith_and_dusk() {
    // At the equator (`latitude_rad = 0.0`), solar elevation reaches `-90°` at 0h midnight,
    // `0°` due East (`+X`) at 6h dawn, `+90°` zenith (`+Y`) at 12h noon, and `0°` due West (`-X`)
    // at 18h dusk.
    let base = WeatherState::from_preset(WeatherPreset::ClearNoon).with_latitude_rad(0.0);

    let midnight = base.with_time_of_day_hours(0.0).evaluate();
    assert!(
        (midnight.solar_elevation_rad - (-FRAC_PI_2)).abs() < 1e-4,
        "0h equator sun must be at nadir (-π/2), got {}",
        midnight.solar_elevation_rad
    );
    assert!(midnight.sun_intensity.abs() <= 1e-6);
    assert!(midnight.lunar_intensity > 0.35);
    assert_eq!(midnight.lighting_phase, LightingPhase::Night);

    let dawn = base.with_time_of_day_hours(6.0).evaluate();
    assert!(
        dawn.solar_elevation_rad.abs() < 1e-5,
        "6h dawn sun must cross the horizon (0 rad), got {}",
        dawn.solar_elevation_rad
    );
    assert!(
        (dawn.sun_direction - Vec3::X).length() < 1e-5,
        "6h dawn sun must rise due East (+X), got {:?}",
        dawn.sun_direction
    );

    let zenith = base.with_time_of_day_hours(12.0).evaluate();
    assert!(
        (zenith.solar_elevation_rad - FRAC_PI_2).abs() < 1e-4,
        "12h equator sun must reach zenith (+π/2), got {}",
        zenith.solar_elevation_rad
    );
    assert!(
        (zenith.sun_direction - Vec3::Y).length() < 1e-5,
        "12h equator sun direction must be +Y, got {:?}",
        zenith.sun_direction
    );
    assert!(zenith.sun_intensity > 2.2);
    assert!(zenith.lunar_intensity.abs() <= 1e-6);
    assert_eq!(zenith.lighting_phase, LightingPhase::Daylight);

    let dusk = base.with_time_of_day_hours(18.0).evaluate();
    assert!(
        dusk.solar_elevation_rad.abs() < 1e-5,
        "18h dusk sun must cross the horizon (0 rad), got {}",
        dusk.solar_elevation_rad
    );
    assert!(
        (dusk.sun_direction - Vec3::NEG_X).length() < 1e-5,
        "18h dusk sun must set due West (-X), got {:?}",
        dusk.sun_direction
    );

    // At temperate northern latitude (`45° N`), noon sun culminates at `+45°` in the Southern
    // (`+Z`) sky while 0h midnight sits at `-45°`.
    let mid_lat = WeatherState::from_preset(WeatherPreset::ClearNoon).with_latitude_deg(45.0);
    let noon_45 = mid_lat.with_time_of_day_hours(12.0).evaluate();
    assert!((noon_45.solar_elevation_rad.to_degrees() - 45.0).abs() < 1e-2);
    assert!(noon_45.sun_direction.z > 0.70);
}

#[test]
fn kelvin_blackbody_locus_and_diurnal_lighting_are_continuous_without_jumps() {
    let warm = kelvin_to_linear_rgb(2000.0);
    let gold = kelvin_to_linear_rgb(3000.0);
    let d65 = kelvin_to_linear_rgb(6500.0);
    let cool = kelvin_to_linear_rgb(9500.0);

    assert!(
        warm[0] > warm[1] && warm[1] > warm[2] && warm[0] > warm[2] * 8.0,
        "2000 K must be rich sunset red-amber, got {warm:?}"
    );
    assert!(gold[0] > gold[1] && gold[1] > gold[2]);
    assert!(
        (d65[0] - 1.0).abs() < 1e-5 && (d65[1] - 1.0).abs() < 1e-5 && (d65[2] - 1.0).abs() < 1e-5,
        "6500 K D65 anchor must be neutral white, got {d65:?}"
    );
    assert!(
        cool[2] > cool[1] && cool[1] > cool[0],
        "9500 K must be cool sky/lunar blue (B > G > R), got {cool:?}"
    );

    // Monotonic R/B ratio and C1 smoothness across 1500 K .. 12000 K.
    let mut prev_rgb = kelvin_to_linear_rgb(1500.0);
    let mut prev_rb = prev_rgb[0] / prev_rgb[2].max(1e-6);
    for step in 1..=210 {
        let k = 1500.0 + step as f32 * 50.0;
        let rgb = kelvin_to_linear_rgb(k);
        let rb = rgb[0] / rgb[2].max(1e-6);
        assert!(
            rb < prev_rb,
            "blackbody R/B ratio must decrease monotonically with temperature at {k} K"
        );
        let max_jump = (rgb[0] - prev_rgb[0])
            .abs()
            .max((rgb[1] - prev_rgb[1]).abs())
            .max((rgb[2] - prev_rgb[2]).abs());
        assert!(
            max_jump < 0.035,
            "discontinuous Kelvin color jump {max_jump} around {k} K"
        );
        prev_rgb = rgb;
        prev_rb = rb;
    }

    // Full 0..24h diurnal sweep in 3-minute (0.05 h) increments: sun Kelvin, direct radiance
    // (`directional_light.color * intensity`), and atmosphere exposure must remain continuous
    // everywhere — including across civil twilight where directional light hands off to moonlight!
    let base = WeatherState::from_preset(WeatherPreset::ClearNoon);
    let mut prev_env = base.with_time_of_day_hours(0.0).evaluate();
    for i in 1..=480 {
        let h = i as f32 * 0.05;
        let env = base.with_time_of_day_hours(h).evaluate();
        assert!(
            (env.sun_kelvin - prev_env.sun_kelvin).abs() < 95.0,
            "sun_kelvin jumped at {h:.2}h: {} -> {}",
            prev_env.sun_kelvin,
            env.sun_kelvin
        );
        let prev_rad = Vec3::from(prev_env.directional_light.color)
            * prev_env.directional_light.intensity
            * prev_env.directional_light.direction.y.max(0.0);
        let cur_rad = Vec3::from(env.directional_light.color)
            * env.directional_light.intensity
            * env.directional_light.direction.y.max(0.0);
        assert!(
            (cur_rad - prev_rad).length() < 0.12,
            "direct horizontal irradiance jumped at {h:.2}h: {prev_rad:?} -> {cur_rad:?}"
        );
        prev_env = env;
    }
}

#[test]
fn preset_transitions_wrap_shortest_arc_and_settle_to_zero_gpu_idle() {
    let mut director = WorldEnvironmentDirector::from_preset(WeatherPreset::StarlitNight);
    assert!(
        director.is_settled(),
        "initial director must start settled (0% GPU)"
    );
    assert_eq!(WeatherPreset::ALL.len(), 6);
    for (idx, preset) in WeatherPreset::ALL.into_iter().enumerate() {
        assert_eq!(preset.index(), idx);
        assert_eq!(WeatherPreset::from_index(idx), Some(preset));
        assert!(!preset.label().is_empty());
    }
    assert_eq!(WeatherPreset::from_index(99), None);

    // Transition across midnight: 23.5h -> DawnMist (6.45h) must advance forward through 0.0h
    // rather than rewinding backwards through noon (12.0h)!
    director.snap_to(
        WeatherState::from_preset(WeatherPreset::StarlitNight).with_time_of_day_hours(23.5),
    );
    assert!(director.is_settled());

    director.set_preset(WeatherPreset::DawnMist);
    assert!(
        !director.is_settled(),
        "new preset target must mark director unsettled during transition"
    );

    let mut crossed_midnight_forward = false;
    for _ in 0..180 {
        director.step(1.0 / 60.0);
        let t = director.current().time_of_day_hours;
        assert!(
            !(8.0..22.0).contains(&t),
            "23.5h -> 6.45h transition must wrap forward across midnight, not through noon (got {t})"
        );
        if (0.0..3.0).contains(&t) {
            crossed_midnight_forward = true;
        }
    }
    assert!(crossed_midnight_forward);
    assert!(
        director.is_settled(),
        "critically-damped transition must converge to is_settled() == true within 3.0s"
    );
    assert_eq!(
        *director.current(),
        WeatherState::from_preset(WeatherPreset::DawnMist)
    );

    // Enabling live day/night cycling (`time_scale != 0.0`) reports `is_settled() == false`;
    // pausing (`time_scale == 0.0`) returns immediately to `is_settled() == true`.
    director.set_time_scale(0.5);
    assert!(!director.is_settled());
    let before_hours = director.current().time_of_day_hours;
    director.step(1.0);
    assert!((director.current().time_of_day_hours - (before_hours + 0.5)).abs() < 1e-4);
    director.set_time_scale(0.0);
    assert!(director.is_settled());
}

#[test]
fn surface_weathering_responds_to_dry_monsoon_rain_and_alpine_blizzard_and_applies_to_scene() {
    let dry = WeatherState::from_preset(WeatherPreset::GoldenHour).evaluate();
    assert!(dry.surface_wetness.abs() <= 1e-6);
    assert!(dry.snow_accumulation.abs() <= 1e-6);
    assert!(dry.rain_intensity.abs() <= 1e-6);
    assert!(!dry.surface_weathering.is_active());

    let monsoon = WeatherState::from_preset(WeatherPreset::MonsoonStorm).evaluate();
    assert!(
        monsoon.surface_wetness > 0.85 && monsoon.rain_intensity > 1.0,
        "monsoon must soak surfaces and drive falling rain streaks: wet={}, rain={}",
        monsoon.surface_wetness,
        monsoon.rain_intensity
    );
    assert!(
        monsoon.surface_weathering.is_active()
            && monsoon.surface_weathering.roughness < 0.12
            && monsoon.surface_weathering.color[0] < 0.10,
        "monsoon SurfaceWeathering must produce mirror-smooth dark puddles: {:?}",
        monsoon.surface_weathering
    );
    assert_eq!(monsoon.lighting_phase, LightingPhase::OvercastStorm);

    let blizzard = WeatherState::from_preset(WeatherPreset::AlpineBlizzard).evaluate();
    assert!(
        blizzard.snow_accumulation > 0.90,
        "blizzard must accumulate heavy alpine snow, got {}",
        blizzard.snow_accumulation
    );
    assert!(
        blizzard.surface_weathering.is_active()
            && blizzard.surface_weathering.roughness > 0.70
            && blizzard.surface_weathering.color[2] > 0.85,
        "blizzard SurfaceWeathering must deposit bright high-roughness snow: {:?}",
        blizzard.surface_weathering
    );
    assert!(
        blizzard.rain_intensity < 0.05,
        "freezing blizzard precipitation must not render liquid rain streaks, got {}",
        blizzard.rain_intensity
    );

    // Verify `apply_to_scene` updates lighting, atmosphere, fog, and opaque non-emissive materials
    // while leaving emissive lantern cores untouched.
    let mut scene = Scene::new();
    let stone = scene.add_mesh(Mesh::new(
        BoxGeometry::new(1.0, 1.0, 1.0),
        StandardMaterial::from_hex(0x807a72),
    ));
    let lantern = scene.add_mesh(Mesh::new(
        BoxGeometry::new(0.2, 0.2, 0.2),
        StandardMaterial::emissive_hex(0xffa23a, 5.0),
    ));

    monsoon.apply_to_scene(&mut scene);
    assert!(scene.atmosphere.is_some());
    assert!(scene.fog.is_some());
    assert!(scene.hemisphere_light.is_some());
    let stamp_after_monsoon = scene.meshes_stamp();
    monsoon.apply_to_scene(&mut scene);
    assert_eq!(
        scene.meshes_stamp(),
        stamp_after_monsoon,
        "idempotent apply_to_scene must preserve meshes_stamp"
    );

    let stone_mat = scene
        .meshes()
        .iter()
        .find(|m| m.node == stone)
        .expect("stone mesh")
        .material;
    assert!((stone_mat.wetness - monsoon.surface_wetness).abs() < 1e-6);
    assert_eq!(stone_mat.weathering, Some(monsoon.surface_weathering));
    let lantern_mat = scene
        .meshes()
        .iter()
        .find(|m| m.node == lantern)
        .expect("lantern mesh")
        .material;
    assert!(lantern_mat.wetness.abs() <= 1e-6);
    assert_eq!(lantern_mat.weathering, None);

    blizzard.apply_to_scene(&mut scene);
    let snow_mat = scene
        .meshes()
        .iter()
        .find(|m| m.node == stone)
        .expect("stone mesh")
        .material;
    assert_eq!(snow_mat.weathering, Some(blizzard.surface_weathering));

    dry.apply_to_scene(&mut scene);
    let dry_mat = scene
        .meshes()
        .iter()
        .find(|m| m.node == stone)
        .expect("stone mesh")
        .material;
    assert!(dry_mat.wetness.abs() <= 1e-6);
    assert_eq!(dry_mat.weathering, None);
}

#[test]
fn director_is_bit_exact_deterministic_and_sanitizes_hostile_inputs() {
    let dt_sequence = [
        1.0 / 60.0,
        1.0 / 120.0,
        0.033,
        1.0 / 60.0,
        0.05,
        1.0 / 90.0,
        0.12,
        1.0 / 60.0,
    ];

    let run = || {
        let mut d = WorldEnvironmentDirector::from_preset(WeatherPreset::DawnMist)
            .with_stiffness(32.0)
            .with_time_scale(0.25);
        d.set_preset(WeatherPreset::MonsoonStorm);
        for &dt in &dt_sequence {
            d.step(dt);
        }
        d.set_preset(WeatherPreset::AlpineBlizzard);
        for &dt in &dt_sequence {
            d.step(dt);
        }
        (*d.current(), d.evaluate())
    };

    let (state_a, env_a) = run();
    let (state_b, env_b) = run();
    assert_eq!(
        state_a.time_of_day_hours.to_bits(),
        state_b.time_of_day_hours.to_bits()
    );
    assert_eq!(
        state_a.cloud_coverage.to_bits(),
        state_b.cloud_coverage.to_bits()
    );
    assert_eq!(
        state_a.precipitation.to_bits(),
        state_b.precipitation.to_bits()
    );
    assert_eq!(state_a.snow_factor.to_bits(), state_b.snow_factor.to_bits());
    assert_eq!(
        env_a.solar_elevation_rad.to_bits(),
        env_b.solar_elevation_rad.to_bits()
    );
    assert_eq!(env_a.sun_kelvin.to_bits(), env_b.sun_kelvin.to_bits());
    assert_eq!(env_a.sun_intensity.to_bits(), env_b.sun_intensity.to_bits());
    assert_eq!(env_a, env_b);

    // Hostile NaN / infinite / negative inputs sanitize cleanly without producing non-finite values.
    let hostile = WeatherState {
        time_of_day_hours: f32::NAN,
        latitude_rad: f32::INFINITY,
        cloud_coverage: -5.0,
        precipitation: f32::NEG_INFINITY,
        snow_factor: 99.0,
        fog_density: f32::NAN,
        wind_speed: -20.0,
        wind_direction_rad: -4.0 * TAU,
    };
    let mut d = WorldEnvironmentDirector::new(hostile)
        .with_stiffness(f32::NAN)
        .with_time_scale(f32::INFINITY);
    d.step(f32::NAN);
    d.step(-1.0);
    d.step(f32::INFINITY);
    let env: EvaluatedEnvironment = d.evaluate();
    assert!(env.sun_direction.is_finite());
    assert!(env.solar_elevation_rad.is_finite());
    assert!(env.sun_kelvin.is_finite());
    assert!(env.sun_intensity.is_finite());
    assert!(env.lunar_intensity.is_finite());
    assert!((0.0..=1.0).contains(&env.snow_accumulation));
    assert!((0.0..=1.0).contains(&env.surface_wetness));
}
