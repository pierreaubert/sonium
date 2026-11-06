//! Pinned AMS mass assembly, products, and constrained solve diagnostics.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/ams_mass.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

type Fields = BTreeMap<i64, [f64; 3]>;
#[derive(Deserialize)]
struct Control {
    physical: BTreeMap<i64, f64>,
    native: BTreeMap<i64, bool>,
    quads: Vec<native::Quad>,
    vector: Fields,
    product: Fields,
    rows: BTreeMap<i64, BTreeMap<i64, f64>>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    nodes: usize,
    quads: usize,
    controls: Vec<Control>,
}

#[derive(Deserialize)]
struct Epoch {
    cycle: usize,
    physical: BTreeMap<i64, f64>,
    native: BTreeMap<i64, bool>,
    quads: Vec<native::Quad>,
    couplings: Vec<native::Coupling>,
    rows: BTreeMap<i64, BTreeMap<i64, f64>>,
}
#[derive(Deserialize)]
struct Runtime {
    commit: String,
    full_case_qualified: bool,
    source_history_values_unchanged: usize,
    epochs: Vec<Epoch>,
}

fn validate_runtime() -> Result<serde_json::Value, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/ams_runtime_source.json.gz");
    let data: Runtime =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.source_history_values_unchanged != 30438
        || data.epochs.iter().map(|e| e.cycle).collect::<Vec<_>>() != [0, 1, 2]
    {
        return Err("invalid AMS runtime source scope".into());
    }
    let mut worst = 0_f64;
    let mut omitted_contact_nodes = Vec::new();
    let mut contact_pairs = Vec::new();
    for e in data.epochs {
        if e.physical.len() != 979 || e.quads.len() != 897 || e.couplings.is_empty() {
            return Err("incomplete original AMS shell/contact matrix".into());
        }
        let shell = native::Mass::from_quads(&e.physical, &e.native, &e.quads)?;
        let full =
            native::Mass::from_quads_and_couplings(&e.physical, &e.native, &e.quads, &e.couplings)?;
        omitted_contact_nodes.push(
            e.rows
                .iter()
                .filter(|&(n, row)| (shell.rows()[n][n] - row[n]).abs() > 1e-12)
                .count(),
        );
        contact_pairs.push(e.couplings.len());
        if full.rows().keys().ne(e.rows.keys()) {
            return Err("AMS runtime node coverage changed".into());
        }
        for (&n, row) in full.rows() {
            let expected = &e.rows[&n];
            for &j in row.keys().chain(expected.keys()) {
                let a = row.get(&j).copied().unwrap_or(0.);
                let b = expected.get(&j).copied().unwrap_or(0.);
                worst = worst.max((a - b).abs() / b.abs().max(1.));
            }
        }
    }
    if worst > 2e-13 || omitted_contact_nodes != [9, 19, 19] {
        return Err(format!(
            "AMS original runtime matrix mismatch:{worst},missing contact nodes:{omitted_contact_nodes:?}"
        ));
    }
    Ok(
        serde_json::json!({"full_case_qualified":false,"source_epochs":3,"nodes":979,"quads":897,
        "source_history_values_unchanged":30438,"worst_scaled_matrix_error":worst,
        "shell_only_missing_contact_nodes":omitted_contact_nodes,"contact_pair_counts":contact_pairs,
        "scope":"Actual original shell/contact AMS matrices at cycles0-2;captured runtime input coefficients validate the operator only. No native full-case trajectory or contact-coefficient evolution qualification."}),
    )
}

fn validate() -> Result<serde_json::Value, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/ams_mass_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.nodes != 979
        || fixture.quads != 897
        || fixture.controls.len() != 10
    {
        return Err("invalid AMS source control scope".into());
    }
    let mut matrix_error = 0_f64;
    let mut product_error = 0_f64;
    let mut solution_error = 0_f64;
    let mut free_residual = 0_f64;
    let mut iterations = 0;
    for c in fixture.controls {
        if c.physical.len() != 979 || c.quads.len() != 897 {
            return Err("incomplete original BOXBEAM topology control".into());
        }
        let mass = native::Mass::from_quads(&c.physical, &c.native, &c.quads)?;
        for (&n, row) in mass.rows() {
            let expected = c.rows.get(&n).ok_or("missing source mass row")?;
            for &j in row.keys().chain(expected.keys()) {
                let a = row.get(&j).copied().unwrap_or(0.);
                let b = expected.get(&j).copied().unwrap_or(0.);
                matrix_error = matrix_error.max((a - b).abs() / b.abs().max(1.));
            }
        }
        let product = mass.apply(&c.vector)?;
        for (&n, v) in &product {
            for (a, b) in v.iter().zip(c.product[&n]) {
                product_error = product_error.max((a - b).abs() / b.abs().max(1.));
            }
        }
        // Source products give a manufactured solution independent of the Rust
        // assembly. Different constrained axes exercise the free inertial RHS.
        let fixed: BTreeMap<_, _> = c
            .vector
            .iter()
            .take(3)
            .enumerate()
            .map(|(axis, (&n, v))| {
                (
                    n,
                    std::array::from_fn(|d| if d == axis { Some(v[d]) } else { None }),
                )
            })
            .collect();
        let solved = mass.solve(&c.product, &fixed, 1e-12)?;
        iterations = iterations.max(solved.iterations);
        free_residual = free_residual.max(solved.relative_free_residual);
        if solved.reaction.values().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite AMS reaction".into());
        }
        for (&n, v) in &solved.acceleration {
            for (a, b) in v.iter().zip(c.vector[&n]) {
                solution_error = solution_error.max((a - b).abs() / b.abs().max(1.));
            }
        }
    }
    if matrix_error > 1e-13
        || product_error > 2e-12
        || solution_error > 2e-9
        || free_residual > 1e-11
    {
        return Err(format!(
            "AMS source/solve errors:matrix {matrix_error},product {product_error},solution {solution_error},residual {free_residual}"
        ));
    }
    Ok(
        serde_json::json!({"full_case_qualified":false,"physical_work_certified":false,
        "actual_runtime":validate_runtime()?,
        "source_matrix_controls":10,"nodes":979,"original_quad_topologies":897,
        "worst_scaled_matrix_error":matrix_error,"worst_scaled_product_error":product_error,
        "worst_scaled_manufactured_solution_error":solution_error,"worst_relative_free_residual":free_residual,
        "maximum_pcg_iterations":iterations,"scope":"Pinned DMELC branch,diagonal reduction and three-axis sparse products on all original BOXBEAM quad topologies,with controlled masses/increments/selections/activation. Constrained SPD solves use source products as independent manufactured RHS. Actual runtime increments,contact/ties,source stopping semantics and full trajectories remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: AMS coupled mass assembly/product/solve controls;no full-case qualification"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn control() -> (BTreeMap<i64, f64>, BTreeMap<i64, bool>, Vec<native::Quad>) {
        (
            (1..=4).map(|n| (n, n as f64)).collect(),
            (1..=4).map(|n| (n, true)).collect(),
            vec![native::Quad {
                nodes: [1, 2, 3, 4],
                increment: 6.,
                enabled: true,
            }],
        )
    }
    #[test]
    fn pinned_assembly_products_and_source_manufactured_solutions_match() {
        validate().unwrap();
    }
    #[test]
    fn prescribed_acceleration_drives_free_nodes_through_nonlocal_inertia() {
        let (physical, selected, quads) = control();
        let mass = native::Mass::from_quads(&physical, &selected, &quads).unwrap();
        let force: Fields = (1..=4).map(|n| (n, [0.; 3])).collect();
        let fixed = BTreeMap::from([
            (1, [Some(2.), None, None]),
            (3, [Some(0.), None, None]),
            (4, [Some(0.), None, None]),
        ]);
        let got = mass.solve(&force, &fixed, 1e-13).unwrap();
        assert!((got.acceleration[&2][0] - 0.4).abs() < 1e-13);
        assert!((got.reaction[&1][0] - 7.6).abs() < 1e-13);
        assert!((got.reaction[&3][0] + 2.4).abs() < 1e-13);
        assert!((got.reaction.values().map(|v| v[0]).sum::<f64>() - 2.8).abs() < 1e-13);
    }
    #[test]
    fn rigid_translation_preserves_physical_mass_and_empty_selection_is_diagonal() {
        let (physical, mut selected, quads) = control();
        let mass = native::Mass::from_quads(&physical, &selected, &quads).unwrap();
        let uniform: Fields = (1..=4).map(|n| (n, [1., -2., 3.])).collect();
        let result = mass.apply(&uniform).unwrap();
        for (&n, v) in &result {
            for axis in 0..3 {
                assert_eq!(v[axis], physical[&n] * uniform[&n][axis]);
            }
        }
        selected.values_mut().for_each(|v| *v = false);
        let empty = native::Mass::from_quads(&physical, &selected, &quads).unwrap();
        assert_eq!(empty.apply(&uniform).unwrap(), result);
        assert!(
            empty
                .rows()
                .values()
                .all(|row| row.values().filter(|&&v| v != 0.).count() == 1)
        );
    }
    #[test]
    fn zero_increments_preserve_physical_inertia_and_validate_connectivity() {
        let (physical, selected, mut quads) = control();
        quads[0].increment = 0.;
        let mut couplings = vec![native::Coupling {
            nodes: [1, 2],
            increment: 0.,
        }];
        let mass = native::Mass::from_quads_and_couplings(&physical, &selected, &quads, &couplings)
            .unwrap();
        for (&id, row) in mass.rows() {
            assert_eq!(row, &BTreeMap::from([(id, physical[&id])]));
        }
        quads[0].nodes[0] = 99;
        assert!(native::Mass::from_quads(&physical, &selected, &quads).is_err());
        quads[0].nodes[0] = 1;
        couplings[0].nodes[1] = 99;
        assert!(
            native::Mass::from_quads_and_couplings(&physical, &selected, &quads, &couplings)
                .is_err()
        );
        quads[0].enabled = false;
        quads[0].increment = f64::NAN;
        assert!(native::Mass::from_quads(&physical, &selected, &quads).is_err());
    }
    #[test]
    fn invalid_assembly_and_solve_inputs_fail_without_mutating_the_operator() {
        let (mut physical, selected, mut quads) = control();
        physical.insert(1, 0.);
        assert!(native::Mass::from_quads(&physical, &selected, &quads).is_err());
        physical.insert(1, 1.);
        quads[0].increment = -1.;
        assert!(native::Mass::from_quads(&physical, &selected, &quads).is_err());
        quads[0].increment = 6.;
        quads[0].nodes[0] = 99;
        assert!(native::Mass::from_quads(&physical, &selected, &quads).is_err());
        quads[0].nodes[0] = 1;
        let mass = native::Mass::from_quads(&physical, &selected, &quads).unwrap();
        let before = format!("{mass:?}");
        let mut force: Fields = (1..=4).map(|n| (n, [0.; 3])).collect();
        force.get_mut(&1).unwrap()[0] = f64::NAN;
        assert!(mass.solve(&force, &BTreeMap::new(), 1e-12).is_err());
        force.get_mut(&1).unwrap()[0] = 0.;
        assert!(
            mass.solve(
                &force,
                &BTreeMap::from([(99, [Some(1.), None, None])]),
                1e-12
            )
            .is_err()
        );
        assert_eq!(format!("{mass:?}"), before);
        quads[0].increment = 1e308;
        let large = vec![quads[0].clone(); 6];
        assert!(native::Mass::from_quads(&physical, &selected, &large).is_err());
    }
}
