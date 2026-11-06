//! Selected active AIRBAGA1 six-term mixture thermodynamic A-phase.
//!
//! Consumes lagged species mass/enthalpy loss rates supplied by the B-phase.
//! Gas work and compression viscosity are retained independently of shell work.

// Rust guideline compliant 2026-10-09
#[path = "leak_airbag_inject2.rs"]
pub(crate) mod config;
#[path = "leak_gas_work_core.rs"]
pub(crate) mod work;
use config::{Configuration, Gas};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct State {
    pub(crate) temperature: f64,
    pub(crate) pressure: f64,
    pub(crate) mass: f64,
    pub(crate) gamma: f64,
    pub(crate) rnm: f64,
    pub(crate) viscous_pressure: f64,
    pub(crate) initial_mass: f64,
    pub(crate) stored: [f64; 5],
    pub(crate) law_levels: [f64; 5],
    pub(crate) reported_work: f64,
    pub(crate) pressure_work: f64,
    pub(crate) injection_enthalpy: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    pub(crate) time: f64,
    pub(crate) dt: f64,
    pub(crate) volume: f64,
    pub(crate) area: f64,
    /// Initial-gas bucket, followed by the five injected species buckets.
    pub(crate) out_mass_rate: [f64; 6],
    pub(crate) out_energy_rate: [f64; 6],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) state: State,
    pub(crate) timestep: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Thermodynamics {
    configuration: Configuration,
    pub(crate) state: State,
    volume: f64,
    allowance: f64,
    surface_density: f64,
    factor: f64,
}
pub(crate) fn h_over_t(gas: Gas, t: f64) -> f64 {
    let [a, b, c, d, e, f] = gas.cp;
    a + 0.5 * b * t + (1. / 3.) * c * t * t + 0.25 * d * t * t * t - e / (t * t)
        + 0.2 * f * t * t * t * t
}
impl Thermodynamics {
    pub(crate) fn configuration(&self) -> &Configuration {
        &self.configuration
    }
    pub(crate) fn working_volume(&self) -> f64 {
        self.volume
    }
    pub(crate) fn physical_volume(&self) -> f64 {
        self.volume - self.allowance
    }
    /// Initializes the original equilibrium gas and empty injected-species buckets.
    ///
    /// Surface density is the starter's area-weighted rho*thickness; factor is
    /// the processed monitored-volume timestep factor. Geometry remains external.
    ///
    /// # Errors
    /// Rejects invalid initial geometry, gas state, surface density or timestep factor.
    pub(crate) fn new(
        configuration: Configuration,
        volume: f64,
        area: f64,
        surface_density: f64,
        factor: f64,
    ) -> Result<Self, String> {
        if [surface_density, factor]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid airbag thermodynamic parameters".into());
        }
        let initial = configuration.initial(volume, area)?;
        let state = State {
            temperature: configuration.temperature,
            pressure: configuration.external_pressure,
            mass: initial.mass,
            gamma: initial.gamma,
            rnm: initial.constant * initial.mass,
            viscous_pressure: 0.,
            initial_mass: initial.mass,
            stored: [0.; 5],
            law_levels: [0.; 5],
            reported_work: 0.,
            pressure_work: 0.,
            injection_enthalpy: 0.,
        };
        Ok(Self {
            configuration,
            state,
            volume: volume + initial.volume_allowance,
            allowance: initial.volume_allowance,
            surface_density,
            factor,
        })
    }

    /// Advances the selected active gas phase atomically from current geometry.
    ///
    /// Includes original averaged cumulative injection, per-species lagged losses,
    /// linearized caloric solve, pressure/gamma, compression viscosity, separate
    /// pressure and reported work, and monitored-volume timestep. Heat exchange,
    /// communication inflow and delayed sensor activation are separate branches.
    ///
    /// # Errors
    /// Rejects invalid geometry/time/loss rates, overdrawn species or nonphysical
    /// and nonfinite derived states. Every committed history remains unchanged.
    pub(crate) fn advance(&mut self, input: Step) -> Result<Response, String> {
        if [input.volume, input.area]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !input.dt.is_finite()
            || input.dt < 0.
            || !input.time.is_finite()
            || input.time < self.configuration.injector.start
            || input
                .out_mass_rate
                .iter()
                .chain(&input.out_energy_rate)
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid active airbag thermodynamic step".into());
        }
        let volume = input.volume + self.allowance;
        let dv = volume - self.volume;
        let old = self.state;
        let t = old.temperature;
        let sample = self.configuration.injector.sample(input.time, input.dt)?;
        let mut next = old;
        let mut left = 0.;
        let mut right = 0.;
        let mut mass = old.mass;
        // AIRBAGA1 first applies every injected species, then its separate loss loop.
        for i in 0..5 {
            let dm = (sample.mass_levels[i] - old.law_levels[i]).max(0.);
            let energy = dm * sample.enthalpies[i];
            right += energy;
            next.injection_enthalpy += energy;
            let g = self.configuration.injector.gases[i];
            right -= dm * t * (h_over_t(g, t) - g.constant());
            next.stored[i] = old.stored[i] + dm;
            next.law_levels[i] = sample.mass_levels[i];
            mass += dm;
        }
        for i in 0..5 {
            let loss = input.out_mass_rate[i + 1] * input.dt;
            let energy = input.out_energy_rate[i + 1] * input.dt;
            let g = self.configuration.injector.gases[i];
            right -= energy;
            right += loss * t * (h_over_t(g, t) - g.constant());
            let cv = g.cp_at(t) - g.constant();
            let stored = next.stored[i] - loss;
            left += stored * cv;
            right += stored * cv * t;
            next.stored[i] = stored;
            mass -= loss;
        }
        let g = self.configuration.initial_gas;
        let loss = input.out_mass_rate[0] * input.dt;
        let energy = input.out_energy_rate[0] * input.dt;
        let initial = old.initial_mass - loss;
        let cv = g.cp_at(t) - g.constant();
        right += loss * t * (h_over_t(g, t) - g.constant());
        right -= energy;
        left += initial * cv;
        right += initial * cv * t;
        mass -= loss;
        next.initial_mass = initial;
        let mut rnm = initial * g.constant();
        for (stored, g) in next.stored.iter().zip(self.configuration.injector.gases) {
            rnm += stored * g.constant();
        }
        // Preserve the original temperature solve's parenthesization (HCONV=0).
        left += 0.5 * (rnm * dv / volume + 0.);
        right -= 0.5 * t * (old.rnm * dv / self.volume + 0.);
        let temperature = (right / left).max(0.);
        let pressure = rnm * temperature / volume;
        let cpi = g.cp_at(temperature);
        let mut cp = initial * cpi;
        let mut cv = initial * (cpi - g.constant());
        for (stored, g) in next.stored.iter().zip(self.configuration.injector.gases) {
            let cpg = g.cp_at(temperature);
            cp += stored * cpg;
            cv += stored * (cpg - g.constant());
        }
        let gamma = cp / cv;
        let viscosity = self.configuration.viscosity;
        let q = if input.dt == 0. || dv > 0. {
            0.
        } else {
            -viscosity * (pressure * input.area * self.surface_density / volume).sqrt() * dv
                / input.area
                / input.dt
        };
        next.reported_work += (0.5 * (pressure + old.pressure + q + old.viscous_pressure)
            - self.configuration.external_pressure)
            * dv;
        next.pressure_work +=
            (0.5 * (pressure + old.pressure) - self.configuration.external_pressure) * dv;
        next.temperature = temperature;
        next.pressure = pressure;
        next.mass = mass;
        next.gamma = gamma;
        next.rnm = rnm;
        next.viscous_pressure = q;
        let cx = (2. * gamma * pressure * volume
            / (gamma - 1.)
            / (mass + input.area * self.surface_density))
            .sqrt();
        let qx = viscosity * cx;
        let timestep =
            self.factor * volume / input.area / (qx + (qx * qx + cx * cx).sqrt()).max(1e-20);
        if [
            volume,
            left,
            right,
            temperature,
            pressure,
            mass,
            gamma,
            rnm,
            q,
            next.reported_work,
            next.pressure_work,
            next.injection_enthalpy,
            timestep,
            initial,
        ]
        .iter()
        .chain(&next.stored)
        .chain(&next.law_levels)
        .any(|v| !v.is_finite())
            || left <= 0.
            || temperature <= 0.
            || pressure <= 0.
            || mass <= 0.
            || gamma <= 1.
            || initial < 0.
            || next.stored.iter().any(|v| *v < 0.)
            || timestep <= 0.
        {
            return Err("nonphysical or overflowing airbag thermodynamic response".into());
        }
        self.state = next;
        self.volume = volume;
        Ok(Response {
            state: next,
            timestep,
        })
    }
}
