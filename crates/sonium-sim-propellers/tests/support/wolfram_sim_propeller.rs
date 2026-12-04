use serde_json::{Value, json};
use sonium_fem::physics::acoustics::aeroacoustics::PropellerSource;
use sonium_sim_propellers::{EvaluationMode, PropellerDesign};
pub fn propeller_case() -> Value {
    let source = PropellerSource::drone_5inch(18_000.0);
    let spectrum =
        PropellerDesign::conventional(source.clone()).spectrum(3, EvaluationMode::FastSurrogate);
    let load_scale = 1.7;
    let mut scaled_source = source.clone();
    scaled_source.thrust *= load_scale;
    scaled_source.torque *= load_scale;
    let scaled_spectrum =
        PropellerDesign::conventional(scaled_source).spectrum(3, EvaluationMode::FastSurrogate);
    let band_hz = [0.0, 100_000.0];

    json!({
        "blade_count": source.n_blades,
        "rpm": source.rpm,
        "thrust_n": source.thrust,
        "torque_nm": source.torque,
        "tip_radius_m": source.tip_radius,
        "sound_speed_m_s": source.speed_of_sound,
        "load_scale": load_scale,
        "a_weighting_band_hz": band_hz,
        "actual_harmonic_indices": spectrum.harmonics.iter().map(|h| h.harmonic).collect::<Vec<_>>(),
        "actual_frequencies_hz": spectrum.harmonics.iter().map(|h| h.frequency_hz).collect::<Vec<_>>(),
        "actual_base_pressures_pa": spectrum.harmonics.iter().map(|h| h.base_pressure_pa).collect::<Vec<_>>(),
        "actual_pressures_pa": spectrum.harmonics.iter().map(|h| h.pressure_pa).collect::<Vec<_>>(),
        "actual_amplitude_reductions": spectrum.harmonics.iter().map(|h| h.amplitude_reduction).collect::<Vec<_>>(),
        "actual_scaled_base_pressures_pa": scaled_spectrum.harmonics.iter().map(|h| h.base_pressure_pa).collect::<Vec<_>>(),
        "actual_a_weighted_pressure_power": spectrum.a_weighted_pressure_power_in_band(band_hz[0], band_hz[1])
    })
}
