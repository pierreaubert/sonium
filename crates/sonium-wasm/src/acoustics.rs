//! Room acoustics calculations

// Rust guideline compliant 2026-10-09

pub use crate::RoomAcoustics;

/// Calculate RT60 using Sabine's formula.
pub fn rt60_sabine(volume: f64, total_absorption: f64) -> f64 {
    if !volume.is_finite() || volume <= 0.0 || !total_absorption.is_finite() {
        return 0.0;
    }
    if total_absorption > 0.0 {
        0.161 * volume / total_absorption
    } else {
        f64::INFINITY
    }
}

/// Calculate RT60 using Eyring's formula.
pub fn rt60_eyring(volume: f64, surface_area: f64, average_alpha: f64) -> f64 {
    if !volume.is_finite()
        || volume <= 0.0
        || !surface_area.is_finite()
        || surface_area <= 0.0
        || !average_alpha.is_finite()
    {
        return 0.0;
    }
    if average_alpha >= 1.0 {
        // Perfect absorption means zero reverberation.
        0.0
    } else if average_alpha > 0.0 {
        let clamped_alpha = average_alpha.min(0.99);
        let ln_term = (1.0 - clamped_alpha).ln();
        if ln_term != 0.0 {
            0.161 * volume / (-surface_area * ln_term)
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    }
}

/// Calculate critical distance where direct and reverberant fields are equal.
///
/// Uses the omnidirectional diffuse-field relation `r_c = 0.057 * sqrt(V / RT60)`.
pub fn critical_distance(volume: f64, rt60: f64) -> f64 {
    if !volume.is_finite() || volume <= 0.0 {
        return 0.0;
    }
    if rt60.is_infinite() && rt60.is_sign_positive() {
        return 0.0;
    }
    if !rt60.is_finite() || rt60 < 0.0 {
        return 0.0;
    }
    if rt60 > 0.0 {
        0.057 * (volume / rt60).sqrt()
    } else {
        f64::INFINITY
    }
}

/// Calculate room acoustics parameters.
pub fn calculate_room_acoustics(
    volume: f64,
    surface_area: f64,
    total_absorption: f64,
    _speed_of_sound: f64,
) -> RoomAcoustics {
    let average_alpha = if surface_area.is_finite()
        && surface_area > 0.0
        && total_absorption.is_finite()
        && total_absorption >= 0.0
    {
        total_absorption / surface_area
    } else {
        0.0
    };

    let rt60_sabine_val = rt60_sabine(volume, total_absorption);
    let rt60_eyring_val = rt60_eyring(volume, surface_area, average_alpha);

    let rt60 = if average_alpha > 0.1 {
        rt60_eyring_val
    } else {
        rt60_sabine_val
    };

    // Schroeder frequency: f_s = 2000 * sqrt(RT60 / V).
    let schroeder_frequency = if rt60.is_finite()
        && rt60 >= 0.0
        && volume.is_finite()
        && volume > 0.0
    {
        2000.0 * (rt60 / volume).sqrt()
    } else {
        500.0
    };

    let critical_distance_val = critical_distance(volume, rt60);

    RoomAcoustics {
        rt60_sabine: rt60_sabine_val,
        rt60_eyring: rt60_eyring_val,
        volume,
        surface_area,
        average_alpha,
        total_absorption,
        schroeder_frequency,
        critical_distance: critical_distance_val,
    }
}
