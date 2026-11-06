//! Experimental gas subcycling with iterated native structural endpoint prediction.
//!
//! This path requires independent source and temporal qualification. It never
//! reads reference trajectories and does not replace original monolithic steps.

// Rust guideline compliant 2026-10-09
use super::{Coupled, FabricContact, mechanics, outflow, positions, surface, thermo};
use std::collections::BTreeMap;
#[path = "leak_multirate_work.rs"]
pub(crate) mod work;

// Bound accidental workloads and reject nonconvergent coupling atomically.
const MAX_SUBSTEPS: usize = 100_000;
const MAX_ITERATIONS: usize = 8;
// Endpoint reductions contain 612 faces; allow their floating-point reduction noise.
const GEOMETRY_TOLERANCE: f64 = 1e-13;

#[derive(Debug)]
pub(crate) struct Response {
    pub(crate) mechanics: mechanics::Response,
    pub(crate) substeps: usize,
    pub(crate) iterations: usize,
    pub(crate) gas_dt: f64,
    pub(crate) geometry_mismatch: f64,
    pub(crate) gas_work: Option<thermo::work::Ledger>,
    pub(crate) work: Option<work::Ledger>,
}

#[derive(Debug, Clone, Copy)]
struct Geometry {
    volume: f64,
    area: f64,
    open: f64,
}

fn geometry(state: &Coupled, response: &surface::Response) -> Result<Geometry, String> {
    let areas =
        state
            .permeability
            .effective_areas(response, &BTreeMap::new(), FabricContact::None)?;
    Ok(Geometry {
        volume: response.volume,
        area: response.area,
        open: areas[0] + areas[1],
    })
}

fn predict(state: &Coupled, pressure: &surface::Response, dt: f64) -> Result<Geometry, String> {
    let nodes = state.nodal_epoch(pressure, dt)?;
    let predicted = nodes
        .iter()
        .map(|(&id, n)| (id, n.state.position))
        .collect();
    geometry(
        state,
        &state.surface.evaluate(
            &predicted,
            state.external_pressure,
            0.,
            state.external_pressure,
        )?,
    )
}

fn mismatch(a: Geometry, b: Geometry) -> f64 {
    [(a.volume, b.volume), (a.area, b.area), (a.open, b.open)]
        .into_iter()
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()))
        .fold(0., f64::max)
}

impl Coupled {
    /// Subcycles original gas operators between iterated structural updates.
    ///
    /// Linear geometry interpolation and mean pressure loading are experimental
    /// approximations. Both structural and gas intervals require refinement checks.
    ///
    /// # Errors
    /// Rejects invalid intervals, mode switching, nonphysical gas states, or
    /// nonconvergent geometry. All coupled state remains unchanged on failure.
    pub(crate) fn advance_subcycled(
        &mut self,
        dt: f64,
        max_gas_dt: f64,
    ) -> Result<Response, String> {
        self.subcycle(dt, max_gas_dt, None, None)
    }

    /// Subcycles with an independent caloric ledger for every accepted gas step.
    ///
    /// # Errors
    /// Rejects invalid integration or independent gas-work closure atomically.
    pub(crate) fn advance_subcycled_audited(
        &mut self,
        dt: f64,
        max_gas_dt: f64,
        ledger: thermo::work::Ledger,
    ) -> Result<Response, String> {
        self.subcycle(dt, max_gas_dt, Some(ledger), None)
    }

    /// Audits gas substeps and the actual mean-pressure structural drift atomically.
    ///
    /// Shell work auditing must be enabled before starting integration.
    ///
    /// # Errors
    /// Rejects invalid gas, nodal, pressure, shell, or contact work without committing state.
    pub(crate) fn advance_subcycled_work(
        &mut self,
        dt: f64,
        max_gas_dt: f64,
        ledger: work::Ledger,
    ) -> Result<Response, String> {
        self.subcycle(dt, max_gas_dt, Some(ledger.gas), Some(ledger))
    }

    fn subcycle(
        &mut self,
        dt: f64,
        max_gas_dt: f64,
        ledger: Option<thermo::work::Ledger>,
        mechanical_work: Option<work::Ledger>,
    ) -> Result<Response, String> {
        if [dt, max_gas_dt].iter().any(|v| !v.is_finite() || *v <= 0.)
            || dt > self.timestep_limit()
            || (self.gas_interval.is_none() && self.mechanics.time != 0.)
        {
            return Err("invalid gas subcycling intervals or integration mode".into());
        }
        let count = (dt / max_gas_dt).ceil();
        if !count.is_finite() || count > MAX_SUBSTEPS as f64 {
            return Err("gas subcycling exceeds substep limit".into());
        }
        let count = (count as usize).max(1);
        let gas_dt = dt / count as f64;
        let current = self.pressure_loads()?;
        let mut start = geometry(self, &current)?;
        // Continue from the committed EOS volume, retaining the previous bounded
        // prediction mismatch instead of introducing an artificial volume jump.
        start.volume = self.gas.physical_volume();
        let mut end = predict(self, &current, dt)?;
        for iteration in 1..=MAX_ITERATIONS {
            let mut gas = self.gas.clone();
            // Rejected predictor iterations must not contribute to the ledger.
            let mut gas_work = ledger;
            let mut terms = work::pressure::Subcycle {
                planned_volume_change: end.volume - start.volume,
                ..Default::default()
            };
            let mut preceding_dt = self.gas_interval.unwrap_or(0.);
            let mut pressure = 0.;
            let mut viscosity = 0.;
            let mut mass = 0.;
            let mut enthalpy = 0.;
            let mut nominal_mass = 0.;
            let mut nominal_enthalpy = 0.;
            let mut timestep = self.gas_timestep;
            for index in 0..count {
                if gas_dt > timestep {
                    return Err("gas substep exceeds physical timestep bound".into());
                }
                let old_fraction = index as f64 / count as f64;
                let fraction = (index + 1) as f64 / count as f64;
                let flow = outflow::evaluate(
                    gas.configuration(),
                    gas.state,
                    gas.working_volume(),
                    start.open + old_fraction * (end.open - start.open),
                    preceding_dt,
                )?;
                let old = gas.state;
                let old_volume = gas.working_volume();
                let before = gas_work.map(|_| thermo::work::Snapshot::capture_gas(&gas));
                let gas_time = self.mechanics.time + fraction * dt;
                let input = thermo::Step {
                    time: gas_time,
                    dt: gas_dt,
                    volume: start.volume + fraction * (end.volume - start.volume),
                    area: start.area + fraction * (end.area - start.area),
                    out_mass_rate: flow.mass_by_species,
                    out_energy_rate: flow.energy_by_species,
                };
                let updated = gas.advance(input)?;
                if mechanical_work.is_some() {
                    // Match the source's reported-work coefficient, independently
                    // of the separately accumulated mean force pressure.
                    let gauge = 0.5
                        * (updated.state.pressure
                            + old.pressure
                            + updated.state.viscous_pressure
                            + old.viscous_pressure)
                        - self.external_pressure;
                    let dv = gas.working_volume() - old_volume;
                    let (reported, rounding) =
                        thermo::work::rounded_add(old.reported_work, gauge * dv);
                    if reported.to_bits() != updated.state.reported_work.to_bits() {
                        return Err(
                            "gas reported work differs from audited substep operators".into()
                        );
                    }
                    terms.mean_gauge_pressure += gauge / count as f64;
                    terms.volume_grid_defect +=
                        gauge * (terms.planned_volume_change / count as f64 - dv);
                    terms.reported_work_rounding -= rounding;
                }
                if let (Some(work), Some(before)) = (gas_work, before) {
                    gas_work = Some(work.advance_substep(before, &gas, input)?);
                }
                // Average gauge pressure to avoid summing the much larger ambient value.
                pressure += 0.5
                    * ((old.pressure - self.external_pressure)
                        + (updated.state.pressure - self.external_pressure))
                    / count as f64;
                viscosity +=
                    0.5 * (old.viscous_pressure + updated.state.viscous_pressure) / count as f64;
                mass += flow.mass_by_species.iter().sum::<f64>() * gas_dt;
                enthalpy += flow.energy_by_species.iter().sum::<f64>() * gas_dt;
                nominal_mass += flow.mass_rate * gas_dt;
                nominal_enthalpy += flow.nominal_energy_rate * gas_dt;
                timestep = updated.timestep;
                preceding_dt = gas_dt;
            }
            let loads = self.surface.evaluate(
                &positions(&self.mechanics),
                self.external_pressure + pressure,
                viscosity,
                self.external_pressure,
            )?;
            let predicted = predict(self, &loads, dt)?;
            let error = mismatch(end, predicted);
            if error > GEOMETRY_TOLERANCE {
                end = predicted;
                continue;
            }
            let totals = [
                self.consumed_outlet_mass + mass,
                self.consumed_outlet_enthalpy + enthalpy,
                self.vent_mass + nominal_mass,
                self.vent_nominal_enthalpy + nominal_enthalpy,
            ];
            if totals.iter().any(|v| !v.is_finite()) {
                return Err("overflowing subcycled outlet history".into());
            }
            let mut mechanics = self.mechanics.clone();
            let response = mechanics.advance_total(&self.mechanical_loads(&loads)?, dt)?;
            let actual = geometry(
                self,
                &self.surface.evaluate(
                    &positions(&mechanics),
                    self.external_pressure,
                    0.,
                    self.external_pressure,
                )?,
            )?;
            if mismatch(predicted, actual) > GEOMETRY_TOLERANCE {
                return Err("structural preview differs from committed geometry".into());
            }
            let pending = mechanical_work
                .map(|ledger| {
                    ledger.prepare(
                        self,
                        loads,
                        viscosity + (self.external_pressure + pressure) - self.external_pressure,
                        dt,
                    )
                })
                .transpose()?;
            let rollback = pending.as_ref().map(|_| self.clone());
            self.mechanics = mechanics;
            self.gas = gas;
            self.gas_timestep = timestep;
            self.current_area = actual.area;
            self.gas_interval = Some(gas_dt);
            [
                self.consumed_outlet_mass,
                self.consumed_outlet_enthalpy,
                self.vent_mass,
                self.vent_nominal_enthalpy,
            ] = totals;
            let measured = pending
                .map(|pending| {
                    pending.finish(
                        self,
                        gas_work.ok_or("missing accepted gas-work ledger")?,
                        terms,
                    )
                })
                .transpose();
            let work = match measured {
                Ok(work) => work,
                Err(error) => {
                    if let Some(previous) = rollback {
                        *self = previous;
                    }
                    return Err(error);
                }
            };
            return Ok(Response {
                mechanics: response,
                substeps: count,
                iterations: iteration,
                gas_dt,
                geometry_mismatch: mismatch(end, actual),
                gas_work,
                work,
            });
        }
        Err("gas/structure endpoint iteration failed to converge".into())
    }
}
