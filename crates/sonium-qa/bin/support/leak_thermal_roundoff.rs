//! Independently replayed floating-point operations in the original thermal solve.

// Rust guideline compliant 2026-10-09
use super::super::{State, Step, Thermodynamics, config::Sample, h_over_t};

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Scalar {
    pub(crate) value: f64,
    /// Rounded value minus the corresponding exact expression over the input floats.
    pub(crate) error: f64,
}
impl Scalar {
    fn new(value: f64) -> Self {
        Self { value, error: 0. }
    }
    fn add(self, other: Self) -> Self {
        let (value, error) = super::rounded_add(self.value, other.value);
        Self {
            value,
            error: self.error + other.error + error,
        }
    }
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            error: -self.error,
        }
    }
    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }
    fn mul(self, other: Self) -> Self {
        let value = self.value * other.value;
        let local = -self.value.mul_add(other.value, -value);
        Self {
            value,
            error: local + self.error * other.value + other.error * self.value
                - self.error * other.error,
        }
    }
    fn div_exact(self, denominator: f64) -> Self {
        let value = self.value / denominator;
        Self {
            value,
            error: (value.mul_add(denominator, -self.value) + self.error) / denominator,
        }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Certificate {
    pub(crate) left: Scalar,
    pub(crate) right: Scalar,
    pub(crate) temperature: f64,
    pub(crate) projection: f64,
    pub(crate) caloric_evaluation: f64,
    pub(crate) pressure_work: f64,
    pub(crate) flux_evaluation: f64,
    pub(crate) inlet_roundoff: f64,
    pub(crate) work: f64,
}

/// Replays the source projection and independently measures arithmetic errors.
///
/// Addition uses TwoSum and products use fused residuals. The accepted temperature,
/// mixture constant and EOS pressures must match the independently replayed operations.
///
/// # Errors
/// Rejects a changed projection, nonfinite arithmetic, or excessive polynomial evaluation errors.
pub(crate) fn evaluate(
    old: State,
    old_volume: f64,
    next: &Thermodynamics,
    input: Step,
    sample: Sample,
) -> Result<Certificate, String> {
    let cfg = next.configuration();
    let new = next.state;
    let t = old.temperature;
    let volume = next.working_volume();
    let dv = volume - old_volume;
    if (input.volume + next.allowance).to_bits() != volume.to_bits()
        || sample.mass_levels != new.law_levels
    {
        return Err("thermal arithmetic inputs differ from the committed gas step".into());
    }
    let mut left = Scalar::default();
    let mut right = Scalar::default();
    let mut inlet_sum = Scalar::default();
    let mut outlet_sum = Scalar::default();
    let mut counter = old.injection_enthalpy;
    let mut inlet_roundoff = 0.;
    for i in 0..5 {
        let dm = (sample.mass_levels[i] - old.law_levels[i]).max(0.);
        let energy = dm * sample.enthalpies[i];
        right = right.add(Scalar::new(energy));
        inlet_sum = inlet_sum.add(Scalar::new(energy));
        let (value, error) = super::rounded_add(counter, energy);
        counter = value;
        inlet_roundoff += error;
        let gas = cfg.injector.gases[i];
        let u_over_t = h_over_t(gas, t) - gas.constant();
        right = right.sub(
            Scalar::new(dm)
                .mul(Scalar::new(t))
                .mul(Scalar::new(u_over_t)),
        );
    }
    if counter.to_bits() != new.injection_enthalpy.to_bits() {
        return Err("thermal inlet counter differs from prescribed additions".into());
    }
    for i in 0..5 {
        let loss = input.out_mass_rate[i + 1] * input.dt;
        let energy = input.out_energy_rate[i + 1] * input.dt;
        let gas = cfg.injector.gases[i];
        let u_over_t = h_over_t(gas, t) - gas.constant();
        right = right.sub(Scalar::new(energy));
        outlet_sum = outlet_sum.add(Scalar::new(energy));
        right = right.add(
            Scalar::new(loss)
                .mul(Scalar::new(t))
                .mul(Scalar::new(u_over_t)),
        );
        let mass_cv = Scalar::new(new.stored[i]).mul(Scalar::new(gas.cp_at(t) - gas.constant()));
        left = left.add(mass_cv);
        right = right.add(mass_cv.mul(Scalar::new(t)));
    }
    let gas = cfg.initial_gas;
    let loss = input.out_mass_rate[0] * input.dt;
    let energy = input.out_energy_rate[0] * input.dt;
    right = right.add(
        Scalar::new(loss)
            .mul(Scalar::new(t))
            .mul(Scalar::new(h_over_t(gas, t) - gas.constant())),
    );
    right = right.sub(Scalar::new(energy));
    outlet_sum = outlet_sum.add(Scalar::new(energy));
    let mass_cv = Scalar::new(new.initial_mass).mul(Scalar::new(gas.cp_at(t) - gas.constant()));
    left = left.add(mass_cv);
    right = right.add(mass_cv.mul(Scalar::new(t)));
    let mut rnm = new.initial_mass * gas.constant();
    for (mass, gas) in new.stored.into_iter().zip(cfg.injector.gases) {
        rnm += mass * gas.constant();
    }
    if rnm.to_bits() != new.rnm.to_bits() {
        return Err("thermal mixture constant differs from independently replayed species".into());
    }
    left = left.add(Scalar::new(0.5).mul(Scalar::new(rnm).mul(Scalar::new(dv)).div_exact(volume)));
    right = right.sub(
        Scalar::new(0.5).mul(Scalar::new(t)).mul(
            Scalar::new(old.rnm)
                .mul(Scalar::new(dv))
                .div_exact(old_volume),
        ),
    );
    let temperature = right.value / left.value;
    if temperature.to_bits() != new.temperature.to_bits() {
        return Err("gas temperature differs from independently replayed source projection".into());
    }
    let projection =
        temperature.mul_add(left.value, -right.value) + right.error - left.error * temperature;
    let old_pressure = Scalar::new(old.rnm)
        .mul(Scalar::new(t))
        .div_exact(old_volume);
    let new_pressure = Scalar::new(rnm)
        .mul(Scalar::new(temperature))
        .div_exact(volume);
    if old_pressure.value.to_bits() != old.pressure.to_bits()
        || new_pressure.value.to_bits() != new.pressure.to_bits()
    {
        return Err("gas pressure differs from independently replayed source EOS".into());
    }
    let pressure_work = Scalar::new(0.5)
        .mul(old_pressure.add(new_pressure))
        .mul(Scalar::new(dv))
        .error;
    let inlet = (new.injection_enthalpy - old.injection_enthalpy) - inlet_roundoff;
    let outlet = input.out_energy_rate.iter().sum::<f64>() * input.dt;
    let flux_evaluation = -(inlet - inlet_sum.value + inlet_sum.error)
        + (outlet - outlet_sum.value + outlet_sum.error);
    let mut caloric_evaluation = 0.;
    let old_masses = std::iter::once(old.initial_mass).chain(old.stored);
    let new_masses = std::iter::once(new.initial_mass).chain(new.stored);
    for (i, ((gas, _old_mass), new_mass)) in std::iter::once(cfg.initial_gas)
        .chain(cfg.injector.gases)
        .zip(old_masses)
        .zip(new_masses)
        .enumerate()
    {
        let dm = if i == 0 {
            0.
        } else {
            (sample.mass_levels[i - 1] - old.law_levels[i - 1]).max(0.)
        };
        let requested_change = dm - input.out_mass_rate[i] * input.dt;
        let u_source = Scalar::new(t).mul(Scalar::new(h_over_t(gas, t) - gas.constant()));
        let internal = super::internal(gas, t);
        let [a, b, c, d, e, f] = gas.cp;
        let cv = (a - gas.constant())
            + b * t
            + c * t * t
            + d * t * t * t
            + e / (t * t)
            + f * t * t * t * t;
        let cv_source = gas.cp_at(t) - gas.constant();
        // Covers the short polynomial evaluation chains; genuine constitutive
        // changes cannot be classified as floating-point evaluation errors.
        let bound = 4096. * f64::EPSILON * internal.abs().max((t * cv_source).abs()).max(1.);
        if (internal - u_source.value).abs() > bound || ((cv - cv_source) * t).abs() > bound {
            return Err("gas caloric primitive differs beyond arithmetic evaluation bounds".into());
        }
        caloric_evaluation += requested_change * (internal - u_source.value + u_source.error)
            + new_mass * (cv - cv_source) * (temperature - t);
    }
    let work = projection + caloric_evaluation + pressure_work + flux_evaluation;
    if ![
        left.value,
        left.error,
        right.value,
        right.error,
        temperature,
        projection,
        caloric_evaluation,
        pressure_work,
        flux_evaluation,
        inlet_roundoff,
        work,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err("nonfinite thermal arithmetic certificate".into());
    }
    Ok(Certificate {
        left,
        right,
        temperature,
        projection,
        caloric_evaluation,
        pressure_work,
        flux_evaluation,
        inlet_roundoff,
        work,
    })
}

#[cfg(test)]
mod tests {
    use super::Scalar;
    #[test]
    fn propagated_errors_preserve_lost_addends_and_product_errors() {
        let tiny = 2_f64.powi(-54);
        let value = Scalar::new(1.).add(Scalar::new(tiny)).mul(Scalar::new(3.));
        assert_eq!(value.value, 3.);
        assert_eq!(value.error, -3. * tiny);
        let cancellation = Scalar::new(1e16)
            .add(Scalar::new(1.))
            .sub(Scalar::new(1e16));
        assert_eq!(cancellation.value, 0.);
        assert_eq!(cancellation.error, -1.);
        let third = Scalar::new(1.).div_exact(3.);
        assert_eq!(third.error, -2_f64.powi(-54) / 3.);
    }
}
