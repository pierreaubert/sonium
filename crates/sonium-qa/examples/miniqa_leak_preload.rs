//! Original LAW19 quad and selected TR3 initial-state composition diagnostic.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Mass and nodal contributions are verified by the companion mass diagnostic."
)]
#[path = "../bin/support/leak_initial_mass.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

#[derive(Deserialize)]
struct Control {
    element: Option<i64>,
    direction: [f64; 2],
    shell_stress: [f64; 3],
    reference_stress: [f64; 3],
    accumulated_strain: [f64; 3],
    energy: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    original_shell_energy: f64,
    controls: Vec<Control>,
}

#[derive(Deserialize)]
struct SourceFlags {
    initial_shell_stress: [f64; 3],
    initial_saved_offset: [f64; 3],
    element: i64,
    drilling: usize,
    legacy_frame: usize,
    ish3n: usize,
    irep: usize,
    npt: usize,
    npt_total: usize,
    direction: [f64; 2],
}
#[derive(Deserialize)]
struct SourceFlagsFixture {
    full_case_qualified: bool,
    records: Vec<SourceFlags>,
}

#[derive(Deserialize)]
struct QuadObservation {
    element: i64,
    direction: [f64; 2],
    shell_stress: [f64; 3],
    saved_offset: [f64; 3],
    local: [f64; 6],
    area: f64,
}
#[derive(Deserialize)]
struct QuadObservations {
    full_case_qualified: bool,
    qbat_is_active: bool,
    active_quad_formulation: String,
    initial: Vec<QuadObservation>,
}

fn validate() -> Result<serde_json::Value, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let state =
        native::initialize(&root.join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"))?;
    let fixture: Fixture = serde_json::from_reader(GzDecoder::new(
        File::open(root.join("goldens/miniqa-refined/LOIS/LEAK_MAT/initial_state_source.json.gz"))
            .map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a" || fixture.controls.len() != 618
    {
        return Err("preload fixture provenance".into());
    }
    let observed: SourceFlagsFixture = serde_json::from_reader(
        File::open(root.join(
            "goldens/miniqa-refined/LOIS/LEAK_MAT/triangle_startup/flags_and_directions.json",
        ))
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if observed.full_case_qualified || observed.records.len() != 24 {
        return Err("source TR3 flag coverage".into());
    }
    let quads: QuadObservations = serde_json::from_reader(
        File::open(root.join("goldens/miniqa-refined/LOIS/LEAK_MAT/quad_startup/initial.json"))
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if quads.full_case_qualified
        || quads.qbat_is_active
        || quads.active_quad_formulation != "IHBE4/CFORC3 with NPT1/MHVIS3"
        || quads.initial.len() != 588
    {
        return Err("original quad formulation evidence changed".into());
    }
    let mut quad_ids = std::collections::BTreeSet::new();
    let mut actual_quad_worst: f64 = 0.;
    for c in &quads.initial {
        if !quad_ids.insert(c.element) {
            return Err("duplicate original quad observation".into());
        }
        let e = state
            .elements
            .get(&c.element)
            .ok_or("missing observed quad")?;
        let native::ReferenceGeometry::Quad(reference) = e.geometry else {
            return Err("observed quad topology differs".into());
        };
        if e.formulation != native::ShellFormulation::OrdinaryQuad4 {
            return Err("original quad must select ordinary IHBE4".into());
        }
        let local: Vec<f64> = reference.local[1..].iter().flatten().copied().collect();
        for (a, b) in e
            .direction
            .iter()
            .copied()
            .chain(e.preload.shell_stress)
            .chain(e.preload.reference_stress)
            .chain(local)
            .chain([reference.area])
            .zip(
                c.direction
                    .into_iter()
                    .chain(c.shell_stress)
                    .chain(c.saved_offset)
                    .chain(c.local)
                    .chain([c.area]),
            )
        {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!(
                    "quad{} actual starter state mismatch: {a} != {b}",
                    c.element
                ));
            }
            actual_quad_worst = actual_quad_worst.max(error);
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for c in &observed.records {
        if !seen.insert(c.element)
            || c.drilling != 0
            || c.legacy_frame != 1
            || c.ish3n != 2
            || c.irep != 0
            || c.npt != 1
            || c.npt_total != 1
        {
            return Err("actual source TR3 controls differ".into());
        }
        let e = state
            .elements
            .get(&c.element)
            .ok_or("missing actual TR3 element")?;
        let native::ReferenceGeometry::Tr3(reference) = e.geometry else {
            return Err("actual source triangle is not TR3".into());
        };
        if reference.frame_mode()
            != sonium_fem::physics::solid::shell::tr3_reference::Tr3Frame::LegacyFirstEdge
        {
            return Err("original source selects legacy first-edge frame".into());
        }
        if e.preload.reference_stress != c.initial_saved_offset {
            return Err("actual source saved startup offsets differ".into());
        }
        for (a, b) in e.preload.shell_stress.iter().zip(c.initial_shell_stress) {
            if (a - b).abs() > 1e-12 {
                return Err("actual source starter preload stress differs".into());
            }
        }
        for (a, b) in e.direction.iter().zip(c.direction) {
            if (a - b).abs() > 1e-12 {
                return Err(format!(
                    "actual source material direction differs for {}: {a} != {b}",
                    c.element
                ));
            }
        }
    }
    let mut count = 0;
    let mut worst: f64 = 0.;
    let mut energy = 0.;
    for c in &fixture.controls {
        let Some(id) = c.element else {
            continue;
        };
        let e = state
            .elements
            .get(&id)
            .ok_or("missing original preload shell")?;
        for (a, b) in e
            .direction
            .iter()
            .zip(c.direction)
            .chain(e.preload.shell_stress.iter().zip(c.shell_stress))
            .chain(e.preload.reference_stress.iter().zip(c.reference_stress))
            .chain(e.preload.strain.iter().zip(c.accumulated_strain))
            .chain([(&e.initial_energy, c.energy)])
        {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!("original element {id} preload {a} != {b}"));
            }
            worst = worst.max(error);
        }
        if e.preload.reference_stress != [0.; 3] {
            return Err("Original initializer must leave runtime offsets zero".into());
        }
        let runtime = e
            .law
            .update(&mut Default::default(), [0.01, 0., 0., 0., 0.], 0., 0., 1.)
            .map_err(|e| e.to_string())?;
        if runtime.stress != [0.; 5] {
            return Err("Runtime law must retain original ZEROSTRESS reset".into());
        }
        energy += e.initial_energy;
        count += 1;
    }
    if count != 612 || (energy - fixture.original_shell_energy).abs() > 1e-12 {
        return Err("original aggregate preload energy mismatch".into());
    }
    // This is a comparison with printed original-engine E0, never an initializer input.
    let original_engine_printed_e0 = 4.470749;
    if (energy - original_engine_printed_e0).abs() > 5e-7 {
        return Err("original printed initial energy mismatch".into());
    }
    Ok(
        serde_json::json!({"scope":"All588 original IHBE4 quads and24 selectedTR3 triangles; actual initializer controls and computed preload energy; no full transient qualification", "mesh_shells":count,"triangle_reference_preload_admitted":true,"actual_triangle_source_controls_checked":24,"actual_triangle_legacy_frame":true,"actual_quad_source_controls_checked":588,"actual_quad_is_qbat":false,"actual_quad_initial_state_worst_scaled_error":actual_quad_worst,"initial_shell_energy":energy,"compiled_original_shell_energy":fixture.original_shell_energy,"engine_printed_initial_internal_energy":original_engine_printed_e0,"worst_scaled_component_error":worst,"full_case_qualified":false,"physical_work_certified":false}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: original quad and selectedTR3 initial-state preload controls");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn original_quad_and_selected_tr3_initial_states_match_compiled_starter() {
        super::validate().unwrap();
    }
}
