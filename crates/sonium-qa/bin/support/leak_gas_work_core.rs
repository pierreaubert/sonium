//! Independent exact caloric accounting for actual coupled gas updates.
//!
//! The source temperature solve linearizes heat capacity at the old temperature.
//! Integrating the caloric polynomial independently retains that defect explicitly.
//! This ledger does not certify mechanical, contact or complete coupled energy.

// Rust guideline compliant 2026-10-09
use super::{State, Step, Thermodynamics, config::Gas};
#[path = "leak_compensated_sum.rs"]
mod accumulation;
#[path = "leak_thermal_roundoff.rs"]
pub(crate) mod thermal;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Snapshot {
    state: State,
    volume: f64,
}
impl Snapshot {
    pub(crate) fn capture_gas(state: &Thermodynamics) -> Self {
        Self {
            state: state.state,
            volume: state.working_volume(),
        }
    }
}

/// Returns rounded addition and its signed error using the error-free TwoSum transform.
pub(crate) fn rounded_add(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let z = sum - a;
    let exact_error = (a - (sum - z)) + (b - z);
    (sum, -exact_error)
}

fn bucket_sum(state: State) -> (f64, f64) {
    let mut sum = 0.;
    let mut rounding = 0.;
    for mass in std::iter::once(state.initial_mass).chain(state.stored) {
        let (next, error) = rounded_add(sum, mass);
        sum = next;
        rounding += error;
    }
    (sum, rounding)
}

#[derive(Debug)]
struct MassRounding {
    difference: f64,
    buckets: [f64; 6],
}
/// Replays mass operators and measures each floating-point addition's error.
fn mass_roundoff(old: State, new: State, rates: [f64; 6], dt: f64) -> Result<MassRounding, String> {
    if rates.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err("invalid mass rates for gas rounding audit".into());
    }
    let mut reported = old.mass;
    let mut reported_error = 0.;
    let mut bucket_error = 0.;
    let mut buckets = [0.; 6];
    for i in 0..5 {
        let injection = (new.law_levels[i] - old.law_levels[i]).max(0.);
        let (next, error) = rounded_add(reported, injection);
        reported = next;
        reported_error += error;
        let (stored, error) = rounded_add(old.stored[i], injection);
        bucket_error += error;
        buckets[i + 1] += error;
        let (stored, error) = rounded_add(stored, -rates[i + 1] * dt);
        bucket_error += error;
        buckets[i + 1] += error;
        if stored.to_bits() != new.stored[i].to_bits() {
            return Err("species bucket differs from independently audited mass operations".into());
        }
    }
    for rate in rates.iter().skip(1).chain(&rates[..1]) {
        let (next, error) = rounded_add(reported, -rate * dt);
        reported = next;
        reported_error += error;
    }
    let (initial, error) = rounded_add(old.initial_mass, -rates[0] * dt);
    bucket_error += error;
    buckets[0] = error;
    if initial.to_bits() != new.initial_mass.to_bits() || reported.to_bits() != new.mass.to_bits() {
        return Err("reported gas mass differs from independently audited mass operations".into());
    }
    Ok(MassRounding {
        difference: reported_error - bucket_error,
        buckets,
    })
}

/// Replays prescribed inlet additions without using a gas energy residual.
#[cfg(test)]
fn inlet_roundoff(old: State, next: &Thermodynamics, time: f64, dt: f64) -> Result<f64, String> {
    let sample = next.configuration().injector.sample(time, dt)?;
    if sample.mass_levels != next.state.law_levels {
        return Err("gas inlet levels differ from prescribed physical inputs".into());
    }
    let mut counter = old.injection_enthalpy;
    let mut error = 0.;
    for i in 0..5 {
        let increment = (sample.mass_levels[i] - old.law_levels[i]).max(0.) * sample.enthalpies[i];
        let (new, rounding) = rounded_add(counter, increment);
        counter = new;
        error += rounding;
    }
    if counter.to_bits() != next.state.injection_enthalpy.to_bits() {
        return Err("gas inlet history differs from independently audited additions".into());
    }
    Ok(error)
}

/// Integrates cv exactly while avoiding subtraction of nearby primitives.
fn caloric_increment(g: Gas, old: f64, new: f64) -> f64 {
    let [a, b, c, d, e, f] = g.cp;
    let delta = new - old;
    delta
        * (a - g.constant()
            + b * (new + old) / 2.
            + c * (new * new + new * old + old * old) / 3.
            + d * (new.powi(3) + new * new * old + new * old * old + old.powi(3)) / 4.
            + e / (old * new)
            + f * (new.powi(4)
                + new.powi(3) * old
                + new * new * old * old
                + new * old.powi(3)
                + old.powi(4))
                / 5.)
}
fn internal(g: Gas, t: f64) -> f64 {
    let [a, b, c, d, e, f] = g.cp;
    (a - g.constant()) * t + b * t * t / 2. + c * t.powi(3) / 3. + d * t.powi(4) / 4. - e / t
        + f * t.powi(5) / 5.
}
/// Integrates cv(T)-cv(old), factoring the quadratic temperature increment.
fn linearization_defect(g: Gas, old: f64, new: f64) -> f64 {
    let [_, b, c, d, e, f] = g.cp;
    let delta = new - old;
    delta
        * delta
        * (b / 2.
            + c * (old + delta / 3.)
            + d * (1.5 * old * old + old * delta + delta * delta / 4.)
            - e / (old * old * new)
            + f * (2. * old.powi(3)
                + 2. * old * old * delta
                + old * delta * delta
                + delta.powi(3) / 5.))
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Ledger {
    pub(crate) steps: usize,
    pub(crate) exact_internal_energy_change: f64,
    /// Inlet energy used by the caloric accounting.
    pub(crate) injection_enthalpy: f64,
    pub(crate) outlet_enthalpy: f64,
    pub(crate) absolute_pressure_volume_work: f64,
    pub(crate) raw_first_law_residual: f64,
    pub(crate) caloric_linearization_defect: f64,
    pub(crate) component_closure: f64,
    pub(crate) worst_scaled_component_closure: f64,
    pub(crate) worst_species_mass_error: f64,
    /// Difference between reported and species accumulation errors, measured per operator.
    pub(crate) source_mass_roundoff: f64,
    pub(crate) worst_accounted_species_mass_error: f64,
    /// Change in the source's accumulated inlet-energy history.
    pub(crate) reported_injection_enthalpy: f64,
    /// Sum of independently measured rounding errors in source inlet additions.
    pub(crate) inlet_history_roundoff: f64,
    /// Caloric work from independently measured species-bucket addition errors.
    pub(crate) species_mass_roundoff_work: f64,
    pub(crate) thermal_arithmetic_work: f64,
    #[serde(skip)]
    totals: [accumulation::Sum; 9],
}
impl Ledger {
    fn finite(&self) -> bool {
        [
            self.exact_internal_energy_change,
            self.injection_enthalpy,
            self.outlet_enthalpy,
            self.absolute_pressure_volume_work,
            self.raw_first_law_residual,
            self.caloric_linearization_defect,
            self.component_closure,
            self.worst_scaled_component_closure,
            self.worst_species_mass_error,
            self.source_mass_roundoff,
            self.worst_accounted_species_mass_error,
            self.reported_injection_enthalpy,
            self.inlet_history_roundoff,
            self.species_mass_roundoff_work,
            self.thermal_arithmetic_work,
        ]
        .into_iter()
        .all(f64::is_finite)
            && self.totals.iter().copied().all(accumulation::Sum::finite)
    }
    /// Measures a committed gas update from independently integrated caloric terms.
    ///
    /// # Errors
    /// Rejects invalid states, nonfinite accounting, species-mass inconsistency or
    /// a local first-law defect exceeding the existing 1e-10 component tolerance.
    pub(crate) fn advance_gas(
        self,
        old: Snapshot,
        next: &Thermodynamics,
        losses: [f64; 6],
        dt: f64,
    ) -> Result<Self, String> {
        self.measure(old, next, losses, dt, None)
    }

    /// Audits prescribed inlet energy, mass-loss operators, and caloric work.
    ///
    /// Raw species-mass discrepancies remain visible. Error-free addition
    /// transforms independently account for the separate source accumulations.
    ///
    /// # Errors
    /// Rejects changed mass operators or unaccounted mass/work defects at existing tolerances.
    pub(crate) fn advance_substep(
        self,
        old: Snapshot,
        next: &Thermodynamics,
        input: Step,
    ) -> Result<Self, String> {
        self.measure(old, next, input.out_energy_rate, input.dt, Some(input))
    }

    fn measure(
        self,
        old: Snapshot,
        next: &Thermodynamics,
        losses: [f64; 6],
        dt: f64,
        input: Option<Step>,
    ) -> Result<Self, String> {
        let new = next.state;
        if !self.finite()
            || !dt.is_finite()
            || dt <= 0.
            || losses.iter().any(|v| !v.is_finite() || *v < 0.)
            || !old.state.temperature.is_finite()
            || old.state.temperature <= 0.
            || !new.temperature.is_finite()
            || new.temperature <= 0.
        {
            return Err("invalid coupled gas-work state or loss interval".into());
        }
        let config = next.configuration();
        let gases = std::iter::once(config.initial_gas).chain(config.injector.gases);
        let old_mass = std::iter::once(old.state.initial_mass).chain(old.state.stored);
        let new_mass = std::iter::once(new.initial_mass).chain(new.stored);
        let mut energy = 0.;
        let mut defect = 0.;
        let mut mass = 0.;
        for ((gas, a), b) in gases.zip(old_mass).zip(new_mass) {
            if !a.is_finite() || !b.is_finite() || a < 0. || b < 0. {
                return Err("invalid gas-work species bucket".into());
            }
            energy += (b - a) * internal(gas, old.state.temperature)
                + b * caloric_increment(gas, old.state.temperature, new.temperature);
            defect += b * linearization_defect(gas, old.state.temperature, new.temperature);
            mass += b;
        }
        let reported_inlet = new.injection_enthalpy - old.state.injection_enthalpy;
        let certificate = input
            .map(|input| {
                let sample = config.injector.sample(input.time, input.dt)?;
                thermal::evaluate(old.state, old.volume, next, input, sample)
            })
            .transpose()?;
        let inlet_error = certificate.map_or(0., |value| value.inlet_roundoff);
        let inlet = reported_inlet - inlet_error;
        let outlet = losses.iter().sum::<f64>() * dt;
        let work = 0.5 * (old.state.pressure + new.pressure) * (next.working_volume() - old.volume);
        let raw = energy - inlet + outlet + work;
        let scale = [
            energy.abs(),
            inlet.abs(),
            outlet.abs(),
            work.abs(),
            defect.abs(),
        ]
        .into_iter()
        .fold(1_f64, f64::max);
        let mass_error = (mass - new.mass).abs();
        let mut result = self;
        let mut mass_work = 0.;
        let accounted_mass_error = if let Some(input) = input {
            let (old_sum, old_reduction) = bucket_sum(old.state);
            let old_error = old.state.mass - old_sum + old_reduction - self.source_mass_roundoff;
            let rounding = mass_roundoff(old.state, new, input.out_mass_rate, dt)?;
            result.source_mass_roundoff += rounding.difference;
            mass_work = rounding
                .buckets
                .into_iter()
                .zip(std::iter::once(config.initial_gas).chain(config.injector.gases))
                .map(|(error, gas)| error * internal(gas, old.state.temperature))
                .sum::<f64>();
            let (_, reduction) = bucket_sum(new);
            old_error
                .abs()
                .max((new.mass - mass + reduction - result.source_mass_roundoff).abs())
        } else {
            mass_error
        };
        let thermal_work = certificate.map_or(0., |value| value.work);
        let closure = raw - defect - mass_work - thermal_work;
        result.steps += 1;
        result.exact_internal_energy_change = result.totals[0].add(energy);
        result.reported_injection_enthalpy += reported_inlet;
        result.inlet_history_roundoff = result.totals[6].add(inlet_error);
        result.injection_enthalpy =
            result.reported_injection_enthalpy - result.inlet_history_roundoff;
        result.species_mass_roundoff_work = result.totals[7].add(mass_work);
        result.thermal_arithmetic_work = result.totals[8].add(thermal_work);
        result.outlet_enthalpy = result.totals[1].add(outlet);
        result.absolute_pressure_volume_work = result.totals[2].add(work);
        result.raw_first_law_residual = result.totals[3].add(raw);
        result.caloric_linearization_defect = result.totals[4].add(defect);
        result.component_closure = result.totals[5].add(closure);
        result.worst_scaled_component_closure = result
            .worst_scaled_component_closure
            .max(closure.abs() / scale);
        result.worst_species_mass_error = result.worst_species_mass_error.max(mass_error);
        result.worst_accounted_species_mass_error = result
            .worst_accounted_species_mass_error
            .max(accounted_mass_error);
        if [
            result.exact_internal_energy_change,
            result.injection_enthalpy,
            result.outlet_enthalpy,
            result.absolute_pressure_volume_work,
            result.raw_first_law_residual,
            result.caloric_linearization_defect,
            result.component_closure,
            result.worst_scaled_component_closure,
            result.worst_species_mass_error,
            result.source_mass_roundoff,
            result.worst_accounted_species_mass_error,
            result.reported_injection_enthalpy,
            result.inlet_history_roundoff,
            result.species_mass_roundoff_work,
            result.thermal_arithmetic_work,
        ]
        .iter()
        .any(|v| !v.is_finite())
            || closure.abs() / scale > 1e-10
            || accounted_mass_error > 1e-14
        {
            return Err(format!(
                "independent coupled gas-work components do not close: caloric={:e}, species_mass_raw={:e}, species_mass_accounted={:e}, dt={:e}",
                closure.abs() / scale,
                mass_error,
                accounted_mass_error,
                dt
            ));
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prescribed_inlet_rounding_rejects_changed_energy_counter() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
        let deck =
            sonium_qa::rad_parse::RadDeck::parse_file(&path).expect("original physical input");
        let configuration = super::super::config::Configuration::from_deck(&deck)
            .expect("original gas configuration");
        let mut gas = Thermodynamics::new(configuration, 299000., 30000., 1e-9, 0.9)
            .expect("positive original gas startup");
        gas.advance(Step {
            time: 0.,
            dt: 0.,
            volume: 299000.,
            area: 30000.,
            out_mass_rate: [0.; 6],
            out_energy_rate: [0.; 6],
        })
        .expect("original A0 startup");
        let old = gas.state;
        let old_volume = gas.working_volume();
        let input = Step {
            time: 0.01,
            dt: 0.01,
            volume: 299000.,
            area: 30000.,
            out_mass_rate: [0.; 6],
            out_energy_rate: [0.; 6],
        };
        let sample = gas
            .configuration()
            .injector
            .sample(input.time, input.dt)
            .expect("prescribed inputs");
        gas.advance(input).expect("physical injection");
        thermal::evaluate(old, old_volume, &gas, input, sample)
            .expect("independent arithmetic trace");
        let temperature = gas.state.temperature;
        gas.state.temperature += 1e-9;
        assert!(
            thermal::evaluate(old, old_volume, &gas, input, sample).is_err(),
            "a changed temperature must not become a rounding-work correction"
        );
        gas.state.temperature = temperature;
        inlet_roundoff(old, &gas, 0.01, 0.01).expect("independent prescribed additions");
        gas.state.injection_enthalpy += 1e-10;
        assert!(
            inlet_roundoff(old, &gas, 0.01, 0.01).is_err(),
            "an arbitrary counter error must not become an accounted rounding defect"
        );
    }
    #[test]
    fn error_free_addition_exposes_lost_small_terms_with_correct_sign() {
        let tiny = 2_f64.powi(-54);
        assert_eq!(rounded_add(1., tiny), (1., -tiny));
        assert_eq!(rounded_add(1., -tiny), (1., tiny));
        assert_eq!(rounded_add(2_f64.powi(53), 1.), (2_f64.powi(53), -1.));
    }
    #[test]
    fn independent_mass_rounding_rejects_changed_reported_mass() {
        let old = State {
            temperature: 300.,
            pressure: 1.,
            mass: 0.75,
            gamma: 1.4,
            rnm: 1.,
            viscous_pressure: 0.,
            initial_mass: 0.125,
            stored: [0.125; 5],
            law_levels: [0.; 5],
            reported_work: 0.,
            pressure_work: 0.,
            injection_enthalpy: 0.,
        };
        let injection = 2_f64.powi(-54);
        let mut new = old;
        new.law_levels[0] = injection;
        new.stored[0] += injection;
        // The smaller bucket retains this increment; the larger total rounds it away.
        assert_eq!(
            mass_roundoff(old, new, [0.; 6], 1.)
                .expect("valid mass operators")
                .difference,
            -injection
        );
        new.mass += 2_f64.powi(-53);
        assert!(
            mass_roundoff(old, new, [0.; 6], 1.).is_err(),
            "mass corruption must not be absorbed"
        );
    }
    #[test]
    fn nonlinear_caloric_integral_retains_exact_quadratic_defect() {
        let gas = Gas {
            molecular_mass: 1.,
            universal: 2.,
            cp: [5., 0.02, 0., 0., 0., 0.],
        };
        assert!((caloric_increment(gas, 300., 310.) - 91.).abs() < 1e-13);
        assert_eq!(linearization_defect(gas, 300., 310.), 1.);
        let new = 300. + 1e-8;
        assert_eq!(
            linearization_defect(gas, 300., new),
            0.01 * (new - 300.).powi(2)
        );
    }
    #[test]
    fn constant_heat_capacity_is_exact_for_expansion_and_cooling() {
        let gas = Gas {
            molecular_mass: 1.,
            universal: 2.,
            cp: [5., 0., 0., 0., 0., 0.],
        };
        assert_eq!(caloric_increment(gas, 300., 400.), 300.);
        assert_eq!(caloric_increment(gas, 400., 300.), -300.);
        assert_eq!(linearization_defect(gas, 300., 400.), 0.);
    }
}
