//! Locate geometric contact-entry candidates from the original initial conditions.
//!
//! This diagnostic does not evolve the coupled model or qualify a case. Its
//! ballistic roots can guide numerical event refinement without source histories.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/small_boule.rs"]
mod native;

fn main() -> Result<(), String> {
    let model = native::Model::for_case(native::Case::Dtmin)?;
    let end = native::Case::Dtmin.end();
    let candidates = native::events::ballistic(&model)?;
    println!(
        "{}",
        serde_json::json!({
            "case": "INTERF/INT_7/igsti/small_boule_igsti/dtmin_02",
            "end": end, "input_geometry_and_initial_velocity_only": true,
            "source_response_used": false, "coupled_evolution_performed": false,
            "full_case_qualified": false, "physical_work_certified": false,
            "candidates": candidates,
        })
    );
    Ok(())
}
