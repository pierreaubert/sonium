use serde_json::{Value, json};
use sonium_sim_pcfan::{
    PcFanBroadbandConfig, PcFanConfig, solve_pc_fan_acoustics, solve_pc_fan_mean_flow,
};
pub fn pc_fan_case() -> Value {
    let mut config = PcFanConfig::bench_120mm();
    config.broadband = PcFanBroadbandConfig::off();
    config.mesh.harmonic_count = 3;
    let design = config.default_design_variables();
    let flow = solve_pc_fan_mean_flow(&config, &design);
    let acoustics = solve_pc_fan_acoustics(&config, &design);

    json!({
        "blade_count": config.blade_count,
        "rpm": config.operating_point.rpm,
        "sound_speed_m_s": config.operating_point.speed_of_sound_m_s,
        "air_density_kg_m3": config.operating_point.air_density_kg_m3,
        "reference_distance_m": config.enclosure.reference_distance_m,
        "hub_radius_m": config.dimensions.hub_radius_m,
        "tip_radius_m": config.dimensions.blade_tip_radius_m,
        "airflow_cfm": flow.airflow_cfm,
        "actual_axial_velocity_m_s": flow.axial_velocity_m_s,
        "actual_mach_number": flow.mach_number,
        "actual_blade_passing_frequency_hz": acoustics.blade_passing_frequency_hz,
        "actual_harmonic_indices": acoustics.harmonics.iter().map(|h| h.harmonic).collect::<Vec<_>>(),
        "actual_harmonic_frequencies_hz": acoustics.harmonics.iter().map(|h| h.frequency_hz).collect::<Vec<_>>(),
        "actual_harmonic_pressures_pa": acoustics.harmonics.iter().map(|h| h.pressure_pa).collect::<Vec<_>>(),
        "actual_harmonic_spl_db": acoustics.harmonics.iter().map(|h| h.sound_pressure_level_db).collect::<Vec<_>>(),
        "actual_harmonic_swl_db": acoustics.harmonics.iter().map(|h| h.sound_power_level_db).collect::<Vec<_>>(),
        "actual_overall_spl_db": acoustics.overall_spl_db,
        "actual_a_weighted_overall_spl_db": acoustics.a_weighted_overall_spl_db,
        "actual_overall_swl_db": acoustics.overall_swl_db
    })
}
