use sonium_sim_speaker_modeling::motor_extraction::{
    CoilSpec, ExtractionConfig, MagnetSpec, MagnetType, MotorGeometry, PolePieceSpec,
    extract_motor_parameters,
};
pub fn validate_motor_extraction_pipeline() -> Result<(), String> {
    let geometry = MotorGeometry {
        magnet: MagnetSpec {
            magnet_type: MagnetType::Neodymium { br: 1.2 },
            inner_radius: 0.018,
            outer_radius: 0.030,
            height: 0.015,
        },
        pole_piece: PolePieceSpec {
            mu_r: 2000.0,
            conductivity: 6.99e6,
            radius: 0.012,
            height: 0.006,
        },
        coil: CoilSpec {
            radius: 0.0155,
            height: 0.012,
            n_turns: 56,
            wire_diameter: 0.0002,
            layers: 2,
        },
        conductive_insert: None,
        air_gap: 0.001,
        coil_displacement_m: 0.0,
    };
    let config = ExtractionConfig {
        x_max: 0.002,
        n_displacement_steps: 2,
        mesh_resolution: 2,
        ..ExtractionConfig::default()
    };
    let result = extract_motor_parameters(&geometry, &config).map_err(|error| error.to_string())?;

    if result.bl_curve.len() != 5
        || result.le_vs_frequency.len() != config.le_frequencies.len()
        || result.re_eddy_vs_frequency.len() != config.le_frequencies.len()
    {
        return Err("motor extraction returned incomplete curves".into());
    }
    if result
        .bl_curve
        .iter()
        .any(|(x, bl)| !x.is_finite() || !bl.is_finite())
        || !result.bl_nominal.is_finite()
        || !result.le_nominal.is_finite()
    {
        return Err("motor extraction returned non-finite parameters".into());
    }
    let zero_bl = result
        .bl_curve
        .iter()
        .find(|(x, _)| x.abs() < 1.0e-15)
        .map(|(_, bl)| *bl)
        .ok_or_else(|| "BL(x) curve is missing the zero-displacement sample".to_string())?;
    if (zero_bl - result.bl_nominal).abs() > 1.0e-12 {
        return Err(format!(
            "BL nominal does not match BL(0): nominal={}, sampled={zero_bl}",
            result.bl_nominal
        ));
    }

    const BL_REFERENCE_TM: f64 = 0.906_070_896_315_195_8;
    const MAX_BL_DRIFT_TM: f64 = 0.02;
    let bl_error = (result.bl_nominal - BL_REFERENCE_TM).abs();
    if bl_error > MAX_BL_DRIFT_TM {
        return Err(format!(
            "motor BL(0) drifted by {bl_error:.4} T·m (limit {MAX_BL_DRIFT_TM:.4}); actual={:.6}, reference={BL_REFERENCE_TM:.6}",
            result.bl_nominal
        ));
    }

    let mut previous_frequency = 0.0;
    let mut previous_inductance = f64::INFINITY;
    let mut previous_resistance = 0.0;
    for (index, ((frequency, inductance), (resistance_frequency, resistance))) in result
        .le_vs_frequency
        .iter()
        .zip(&result.re_eddy_vs_frequency)
        .enumerate()
    {
        if frequency != resistance_frequency
            || !frequency.is_finite()
            || !inductance.is_finite()
            || !resistance.is_finite()
            || *frequency <= previous_frequency
            || *inductance <= 0.0
            || *inductance > previous_inductance
            || *resistance < previous_resistance
        {
            return Err(format!(
                "motor Le/Re curve violates finiteness, passivity, or monotonicity at index {index}"
            ));
        }
        previous_frequency = *frequency;
        previous_inductance = *inductance;
        previous_resistance = *resistance;
    }

    println!("Motor extraction full-pipeline physics validation:");
    println!(
        "  BL(0)={:.6} T·m, Le(DC)={:.6} mH, BL drift={bl_error:.3e} T·m",
        result.bl_nominal,
        result.le_nominal * 1.0e3
    );
    Ok(())
}

#[test]
#[ignore = "release validation workload"]
fn motor_extraction_pipeline() -> Result<(), String> {
    validate_motor_extraction_pipeline()
}
