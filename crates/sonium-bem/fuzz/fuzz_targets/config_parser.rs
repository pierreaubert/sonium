#![no_main]

use libfuzzer_sys::fuzz_target;
use sonium_bem::core::io::native::{parse_config, serialize_config, BemConfig, ConfigFormat};

// TOML admits nonfinite values that JSON cannot encode. Compare every
// physical scalar and coordinate over their common finite domain.
fn numbers(config: &BemConfig) -> Vec<f64> {
    let physics = &config.physics;
    let mut values = vec![
        physics.frequency,
        physics.speed_of_sound,
        physics.density,
        physics.reference_pressure,
        config.solver.tolerance,
        config.bem.coupling_parameter,
    ];
    for nodes in [&config.mesh.nodes, &config.output.evaluation_points]
        .into_iter()
        .flatten()
    {
        values.extend(nodes.iter().flatten().copied());
    }
    values.extend(config.mesh.symmetry_origin.into_iter().flatten());
    for bc in &config.boundary_conditions {
        values.extend([bc.value, bc.value_imag]);
    }
    for wave in &config.sources.plane_waves {
        values.extend(wave.direction);
        values.extend([wave.amplitude, wave.phase]);
    }
    for point in &config.sources.point_sources {
        values.extend(point.position);
        values.extend([point.amplitude, point.phase]);
    }
    values
}

fuzz_target!(|bytes: &[u8]| {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return;
    };
    for (source, destination) in [
        (ConfigFormat::Json, ConfigFormat::Toml),
        (ConfigFormat::Toml, ConfigFormat::Json),
    ] {
        let Ok(config) = parse_config(text, source) else {
            continue;
        };
        let Ok(physics) = config.try_to_physics_params() else {
            continue;
        };
        assert_eq!(
            physics.tau,
            if config.physics.external_problem {
                1.0
            } else {
                -1.0
            }
        );
        let expected = numbers(&config);
        if !expected.iter().all(|x| x.is_finite()) {
            continue;
        }
        let Ok(encoded) = serialize_config(&config, destination) else {
            continue;
        };
        let reloaded =
            parse_config(&encoded, destination).expect("read back emitted finite configuration");
        assert_eq!(
            config.physics.external_problem,
            reloaded.physics.external_problem
        );
        assert_eq!(config.mesh.elements, reloaded.mesh.elements);
        let actual = numbers(&reloaded);
        assert_eq!(actual.len(), expected.len());
        let round_trip = reloaded.try_to_physics_params().unwrap();
        for (x, y) in expected
            .into_iter()
            .zip(actual)
            .chain([(physics.wave_number, round_trip.wave_number)])
        {
            assert!(x == y || (x - y).abs() <= 8.0 * f64::EPSILON * x.abs().max(f64::MIN_POSITIVE));
        }
        for (x, y) in config
            .boundary_conditions
            .iter()
            .zip(&reloaded.boundary_conditions)
        {
            assert_eq!(x.elements, y.elements);
            assert_eq!(
                std::mem::discriminant(&x.bc_type),
                std::mem::discriminant(&y.bc_type)
            );
        }
    }
});
