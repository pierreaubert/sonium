use num_complex::Complex64;
use serde_json::{Value, json};
use sonium_sim_speaker_modeling::{
    AcousticMedium, baffled_piston_directivity, baffled_piston_far_field_pressure,
    baffled_piston_mechanical_radiation_impedance,
};

fn complex_json(value: Complex64) -> Value {
    json!([value.re, value.im])
}

pub fn speaker_modeling_case() -> Value {
    let medium = AcousticMedium::standard_air();
    let radius_m = 0.082;
    let frequency_hz = 750.0;
    let angles_deg = [0.0, 30.0, 60.0, 90.0];
    let velocity_rms = Complex64::new(0.03, -0.01);
    let distances_m = [1.15, 2.3, 4.6];
    let far_field_angle_deg = 37.0;
    let directivity = angles_deg.map(|angle| {
        baffled_piston_directivity(radius_m, frequency_hz, angle, medium)
            .expect("evaluate piston directivity")
    });
    let pressures = distances_m.map(|distance_m| {
        baffled_piston_far_field_pressure(
            radius_m,
            frequency_hz,
            velocity_rms,
            distance_m,
            far_field_angle_deg,
            medium,
        )
        .expect("evaluate piston far field")
    });
    let impedance_frequencies_hz = [0.25, 125.0, 750.0, 2_500.0];
    let impedances = impedance_frequencies_hz.map(|frequency| {
        baffled_piston_mechanical_radiation_impedance(radius_m, frequency, medium)
            .expect("evaluate piston radiation impedance")
    });

    json!({
        "radius_m": radius_m,
        "frequency_hz": frequency_hz,
        "angles_deg": angles_deg,
        "density_kg_m3": medium.density_kg_per_m3,
        "sound_speed_m_s": medium.sound_speed_m_per_s,
        "velocity_rms": complex_json(velocity_rms),
        "distances_m": distances_m,
        "far_field_angle_deg": far_field_angle_deg,
        "actual_directivity": directivity,
        "actual_far_field_pressures": pressures.map(complex_json),
        "impedance_frequencies_hz": impedance_frequencies_hz,
        "actual_mechanical_radiation_impedances": impedances.map(complex_json)
    })
}
