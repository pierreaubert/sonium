use sonium_bem::core::io::native::{
    BoundaryConditionType, ConfigFormat, parse_config, serialize_config,
};

#[test]
fn equivalent_native_formats_preserve_physical_boundary_and_source() {
    for (source, format, other_format) in [
        (
            include_str!("../fuzz/corpus/config_parser/velocity.json"),
            ConfigFormat::Json,
            ConfigFormat::Toml,
        ),
        (
            include_str!("../fuzz/corpus/config_parser/velocity.toml"),
            ConfigFormat::Toml,
            ConfigFormat::Json,
        ),
    ] {
        for amplitude in [1.5, 3.0] {
            let input = source.replace("1.5", &amplitude.to_string());
            let mut record = parse_config(&input, format).unwrap();
            for external in [true, false] {
                record.physics.external_problem = external;
                let encoded = serialize_config(&record, other_format).unwrap();
                let converted = parse_config(&encoded, other_format).unwrap();
                assert_eq!(converted.physics.external_problem, external);
                assert_eq!(converted.sources.plane_waves[0].amplitude, amplitude);
                assert_eq!(converted.boundary_conditions[0].value_imag, -0.01);
                let physical = converted.try_to_physics_params().unwrap();
                assert_eq!(physical.tau, if external { 1.0 } else { -1.0 });
                assert!((physical.wave_number - 2.5 * std::f64::consts::PI).abs() < 1e-14);
            }
            record.physics.external_problem = true;
            let medium = record.try_to_physics_params().unwrap();
            assert_eq!(medium.tau, 1.0);
            record.physics.external_problem = false;
            assert_eq!(record.to_physics_params().tau, -1.0);
            assert_eq!(record.try_to_physics_params().unwrap().tau, -1.0);
            assert!((medium.wave_number - 2.5 * std::f64::consts::PI).abs() < 1e-14);
            assert!(
                matches!(record.boundary_conditions.as_slice(), [bc] if matches!(bc.bc_type, BoundaryConditionType::Velocity) && bc.elements == (0,0) && bc.value == 0.02 && bc.value_imag == -0.01)
            );
            assert!(
                matches!(record.sources.plane_waves.as_slice(), [wave] if wave.amplitude == amplitude && wave.phase == 0.2 && wave.direction == [0.,0.,1.])
            );
        }
    }
}
