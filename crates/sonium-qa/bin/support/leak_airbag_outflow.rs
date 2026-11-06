//! Selected AIRBAGB1 isentropic porous flow and six-bucket loss split.

// Rust guideline compliant 2026-02-21
use super::thermo::{State, config::Configuration, h_over_t};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Flow {
    pub(crate) specific_enthalpy: f64,
    pub(crate) critical_pressure: f64,
    pub(crate) velocity_cap: f64,
    pub(crate) exit_density: f64,
    pub(crate) velocity: f64,
    pub(crate) volume_rate: f64,
    pub(crate) mass_rate: f64,
    /// Source porous-vent observation; species enthalpy losses are stored separately.
    pub(crate) nominal_energy_rate: f64,
    pub(crate) mass_by_species: [f64; 6],
    pub(crate) energy_by_species: [f64; 6],
}
/// Evaluates the selected common cap, isentropic outlet and original species split.
///
/// `dt` is the source B-phase DT1 interval. The caller supplies the sum of
/// effective porous areas after contact blockage and material permeability.
/// There are no communication, prescribed-velocity or incoming-flow branches here.
///
/// # Errors
/// Rejects invalid gas/geometry/area/time, overdrawn buckets or overflowing rates.
pub(crate) fn evaluate(
    configuration: &Configuration,
    state: State,
    volume: f64,
    open_area: f64,
    dt: f64,
) -> Result<Flow, String> {
    if [
        state.pressure,
        state.temperature,
        state.mass,
        state.gamma,
        state.rnm,
        volume,
        configuration.external_pressure,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v <= 0.)
        || state.gamma <= 1.
        || !open_area.is_finite()
        || open_area < 0.
        || !dt.is_finite()
        || dt < 0.
        || [state.initial_mass]
            .iter()
            .chain(&state.stored)
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid selected AIRBAGB1 flow input".into());
    }
    let t = state.temperature;
    let gamma = state.gamma;
    let p = state.pressure;
    let pext = configuration.external_pressure;
    let ro = state.mass / volume;
    let critical_pressure = p * (2. / (gamma + 1.)).powf(gamma / (gamma - 1.));
    let mut h = state.initial_mass * t * h_over_t(configuration.initial_gas, t);
    for (mass, gas) in state.stored.iter().zip(configuration.injector.gases) {
        h += mass * t * h_over_t(gas, t);
    }
    h /= state.mass.max(1e-20);
    let mut out = Flow {
        specific_enthalpy: h,
        critical_pressure,
        velocity_cap: 0.,
        exit_density: 0.,
        velocity: 0.,
        volume_rate: 0.,
        mass_rate: 0.,
        nominal_energy_rate: 0.,
        mass_by_species: [0.; 6],
        energy_by_species: [0.; 6],
    };
    if open_area > 0. {
        let density_for_cap = ro * (pext / p).powf(1. / gamma);
        // Source TEMP is formed before HSPEC*TEMP*DT1; retain that product order.
        let temp = density_for_cap * open_area;
        let cap = 0.5 * (p - pext) * volume / (gamma - 1.) / (h * temp * dt).max(1e-20);
        out.velocity_cap = cap.min(0.5 * volume / (open_area * dt).max(1e-20)).max(0.);
        let exit_pressure = pext.max(critical_pressure);
        out.exit_density = ro * (exit_pressure / p).powf(1. / gamma);
        let velocity2 = 2. * gamma / (gamma - 1.) * p / ro
            * (1. - (exit_pressure / p).powf((gamma - 1.) / gamma));
        out.velocity = velocity2.max(0.).sqrt().min(out.velocity_cap);
        out.volume_rate = open_area * out.velocity;
        out.mass_rate = out.volume_rate * out.exit_density;
    }
    out.nominal_energy_rate = out.mass_rate * h;
    let masses = [state.initial_mass].into_iter().chain(state.stored);
    let gases = [configuration.initial_gas]
        .into_iter()
        .chain(configuration.injector.gases);
    for (i, (mass, gas)) in masses.zip(gases).enumerate() {
        let bucket_rnm = mass * gas.constant();
        out.mass_by_species[i] = bucket_rnm / state.rnm.max(1e-20) * out.mass_rate;
        out.energy_by_species[i] = out.mass_by_species[i] * t * h_over_t(gas, t);
    }
    if [
        h,
        critical_pressure,
        out.velocity_cap,
        out.exit_density,
        out.velocity,
        out.volume_rate,
        out.mass_rate,
        out.nominal_energy_rate,
    ]
    .iter()
    .chain(&out.mass_by_species)
    .chain(&out.energy_by_species)
    .any(|v| !v.is_finite())
        || h <= 0.
    {
        return Err("overflowing selected AIRBAGB1 flow response".into());
    }
    Ok(out)
}
