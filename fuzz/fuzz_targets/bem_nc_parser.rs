#![no_main]

use libfuzzer_sys::fuzz_target;
use sonium_bem::core::io::nc_format::{NcInputConfig, parse_nc_input_string};
use std::path::PathBuf;

// Fuzz the legacy NC.inp boundary without allowing arbitrary input to turn
// into a filesystem operation. The parser must return a typed error or a
// valid config, never panic on malformed sections or numeric tokens.
//
// Semantic oracle (2026-12-04 review): "parsed" is not "accepted". Rust's
// `f64` parsing accepts "NaN"/"inf" tokens, so a parse-only harness cannot
// see configs that carry non-finite values into the solver. Every float
// field of an accepted config must be finite, and repeated parses of the
// same input must agree.
fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let config = match parse_nc_input_string(&text, PathBuf::from(".")) {
        Ok(config) => config,
        Err(_) => return,
    };

    let repeated =
        parse_nc_input_string(&text, PathBuf::from(".")).expect("accepted input must parse again");
    assert_eq!(
        format!("{config:?}"),
        format!("{repeated:?}"),
        "nondeterministic parse for identical input"
    );

    assert_finite_config(&config);
});

/// Every float field of an accepted config must be finite: the solver
/// boundary (`PhysicsParams::validate`) rejects non-finite values, so a
/// non-finite field here is a config that was accepted but is unusable.
fn assert_finite_config(config: &NcInputConfig) {
    for (field, value) in [
        (
            "main_params_iv.speed_of_sound",
            config.main_params_iv.speed_of_sound,
        ),
        ("main_params_iv.density", config.main_params_iv.density),
        (
            "main_params_iv.reference_pressure",
            config.main_params_iv.reference_pressure,
        ),
        ("main_params_ii.reserved2", config.main_params_ii.reserved2),
    ] {
        assert!(value.is_finite(), "{field} is non-finite: {value}");
    }
    for (index, value) in config.main_params_iv.reserved.iter().enumerate() {
        assert!(
            value.is_finite(),
            "main_params_iv.reserved[{index}] is non-finite"
        );
    }
    for (index, value) in config.control_params_ii.iter().enumerate() {
        assert!(
            value.is_finite(),
            "control_params_ii[{index}] is non-finite"
        );
    }
    for (index, (time, frequency, phase)) in config.frequency_curve.iter().enumerate() {
        assert!(
            time.is_finite() && frequency.is_finite() && phase.is_finite(),
            "frequency_curve[{index}] is non-finite"
        );
    }
    if let Some(symmetry) = &config.symmetry {
        for (index, coordinate) in symmetry.origin.iter().enumerate() {
            assert!(
                coordinate.is_finite(),
                "symmetry.origin[{index}] is non-finite"
            );
        }
    }
    for (index, boundary) in config.boundary_conditions.iter().enumerate() {
        assert!(
            boundary.value_re.is_finite() && boundary.value_im.is_finite(),
            "boundary_conditions[{index}] is non-finite"
        );
    }
    for (index, wave) in config.plane_waves.iter().enumerate() {
        assert!(
            wave.direction.iter().all(|component| component.is_finite()),
            "plane_waves[{index}] direction is non-finite"
        );
        assert!(
            wave.amplitude_re.is_finite() && wave.amplitude_im.is_finite(),
            "plane_waves[{index}] amplitude is non-finite"
        );
    }
    for (index, source) in config.point_sources.iter().enumerate() {
        assert!(
            source
                .position
                .iter()
                .all(|component| component.is_finite()),
            "point_sources[{index}] position is non-finite"
        );
        assert!(
            source.amplitude_re.is_finite() && source.amplitude_im.is_finite(),
            "point_sources[{index}] amplitude is non-finite"
        );
    }
}
