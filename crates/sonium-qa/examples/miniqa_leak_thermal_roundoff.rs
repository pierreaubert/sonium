//! Controlled gas updates with exact-arithmetic controls for the thermal replay.

#![expect(
    clippy::duplicate_mod,
    reason = "Original constitutive kernels share stateless helpers."
)]

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Only gas operators and original startup geometry are used here."
)]
#[path = "../bin/support/leak_gas_mechanics.rs"]
mod native;
use std::path::Path;

fn state(value: native::thermo::State) -> serde_json::Value {
    serde_json::json!({"temperature":value.temperature,"pressure":value.pressure,
        "rnm":value.rnm,"masses":[value.initial_mass,value.stored[0],value.stored[1],
            value.stored[2],value.stored[3],value.stored[4]],
        "levels":value.law_levels,"inlet_counter":value.injection_enthalpy})
}

fn main() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
    let model = native::Coupled::new(&path, 0.9_f32 as f64)?;
    let geometry = model.pressure_loads()?;
    let (_, areas) = model.original_porous_flow()?;
    let mut gas = model.gas;
    let volume = gas.physical_volume();
    // A small prescribed oscillation exercises both compression and expansion.
    // This controlled thermodynamic experiment does not represent mesh evolution.
    let dt = 1.25e-7;
    let selected = [0, 1, 3, 31, 255, 4095, 131071, 199999];
    let mut controls = Vec::with_capacity(selected.len());
    let mut ledger = native::thermo::work::Ledger::default();
    let mut previous_dt = 0.;
    for index in 0..200000 {
        let time = (index + 1) as f64 * dt;
        let flow = native::outflow::evaluate(
            gas.configuration(),
            gas.state,
            gas.working_volume(),
            areas[0] + areas[1],
            previous_dt,
        )?;
        let input = native::thermo::Step {
            time,
            dt,
            volume: volume * (1. + 1e-7 * (100. * time).sin()),
            area: geometry.area,
            out_mass_rate: flow.mass_by_species,
            out_energy_rate: flow.energy_by_species,
        };
        let old = gas.state;
        let old_volume = gas.working_volume();
        let snapshot = native::thermo::work::Snapshot::capture_gas(&gas);
        let sample = gas.configuration().injector.sample(time, dt)?;
        gas.advance(input)?;
        ledger = ledger.advance_substep(snapshot, &gas, input)?;
        if selected.contains(&index) {
            let certificate =
                native::thermo::work::thermal::evaluate(old, old_volume, &gas, input, sample)?;
            let gases: Vec<_> = std::iter::once(gas.configuration().initial_gas)
                .chain(gas.configuration().injector.gases)
                .collect();
            let cvs: Vec<_> = gases
                .iter()
                .map(|g| g.cp_at(old.temperature) - g.constant())
                .collect();
            let us: Vec<_> = gases
                .iter()
                .map(|g| native::thermo::h_over_t(*g, old.temperature) - g.constant())
                .collect();
            let cp: Vec<_> = gases.iter().map(|g| g.cp).collect();
            let constants: Vec<_> = gases.iter().map(|g| g.constant()).collect();
            controls.push(serde_json::json!({"old":state(old),"new":state(gas.state),
                "old_volume":old_volume,"new_volume":gas.working_volume(),
                "dt":dt,"time":time,"sample_levels":sample.mass_levels,
                "sample_enthalpies":sample.enthalpies,"out_mass_rates":input.out_mass_rate,
                "out_energy_rates":input.out_energy_rate,"cv":cvs,"u_over_t":us,
                "cp":cp,"constants":constants,
                "certificate":certificate}));
        }
        previous_dt = dt;
    }
    let last = controls.last().ok_or("missing arithmetic controls")?;
    println!(
        "{}",
        serde_json::json!({"scope":"Controlled prescribed-volume gas experiment; not fullcase motion",
        "steps":ledger.steps,"controls":controls,"ledger":ledger,
        "last_time":last["time"],"full_case_qualified":false,"physical_work_certified":false})
    );
    Ok(())
}
