//! Discrete-parity gate for the original TYPE25 tetra4 transient.
//!
//! The native runner is compared cycle-by-cycle against two external
//! trajectories of the unchanged original mesh (diagnostic starter
//! adds only history output; engines cap the timestep with /DTIX):
//! the coarse branch (dt=1e-4) over the full END=5 trajectory, and
//! the fine branch (dt=5e-5) over the prefix t<=1.40. Beyond that
//! prefix the fine branch amplifies 1e-10 floating-point differences
//! (the vendor coarse/fine pair itself differs by 13.8%/15.0% RMS on
//! node-13 DX/VX, gated below as separation evidence), so full
//! fine-trajectory agreement is recorded informationally, not gated:
//! discrete contact events on that branch were independently proven
//! cycle-identical with an instrumented vendor engine
//! (secondary 534 activation/deactivation/reactivation at cycles
//! 28245/28271/28322 and secondary 9 owner switch at 28289).

// Rust guideline compliant 2026-02-21

#[allow(dead_code)]
#[path = "support/type25_tetra_material.rs"]
mod tetra_material;

use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{io::BufRead, process::ExitCode};

const ID: &str = "fem.opencourant.type25-tetra.discrete-parity.v1";
const STARTER: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/transient_starter.rad"
);
const COARSE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/transient_coarse_engine.rad"
);
const FINE_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/transient_fine_engine.rad"
);
const COARSE_REFERENCE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/transient_coarse_reference.jsonl.gz"
);
const FINE_REFERENCE: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/transient_fine_reference.jsonl.gz"
);
const ORIGINAL_STARTER_SHA: &str =
    "d2483e05ab18c3be1010f116967c126338258ddd9e8212a09ddd76d785aa65e0";
const STARTER_SHA: &str = "8ac51966c19ccac952defcdaf2070eae28951078adfa3385d1e01a591fefef02";
const COARSE_ENGINE_SHA: &str = "83c22cb52eead07b1cb08ebdfc53f52ccbba866a05993758faecf3aee770588a";
const FINE_ENGINE_SHA: &str = "eefc3e5f7e8d110454b42d9ef1f6c0d7e128f277ea345d9a294dc2e8cec92d68";
const NODES: [usize; 3] = [13, 14, 170];
/// Fine-branch discrete-parity prefix: measured error stays below
/// 1e-8 through t=1.4188; 1.40 keeps a safety margin.
const FINE_PREFIX_END: f64 = 1.40;

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Reference {
    dt: f64,
    // Per sample: [time, then per node DX..VZ flattened in NODES order]
    rows: Vec<(f64, [[f64; 6]; 3], [f64; 23])>,
}

fn read_reference(
    bytes: &[u8],
    engine: &str,
    engine_sha: &str,
    dt: f64,
) -> Result<Reference, String> {
    if checksum(STARTER.as_bytes()) != STARTER_SHA || checksum(engine.as_bytes()) != engine_sha {
        return Err("retained diagnostic deck hash mismatch".into());
    }
    let reader = std::io::BufReader::new(flate2::read::GzDecoder::new(bytes));
    let mut lines = reader.lines();
    let meta_line = lines
        .next()
        .ok_or("empty reference")?
        .map_err(|e| e.to_string())?;
    let doc: serde_json::Value = serde_json::from_str(&meta_line).map_err(|e| e.to_string())?;
    let meta = &doc["meta"];
    if meta["original_sha256"].as_str() != Some(ORIGINAL_STARTER_SHA)
        || meta["starter_deck_sha256"].as_str() != Some(STARTER_SHA)
        || meta["engine_deck_sha256"].as_str() != Some(engine_sha)
        || meta["dt"].as_f64() != Some(dt)
        || meta["end_time"].as_f64() != Some(5.0)
    {
        return Err("reference provenance mismatch".into());
    }
    let mut rows = Vec::new();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let time = v["t"].as_f64().ok_or("missing sample time")?;
        let mut nodes = [[0.0; 6]; 3];
        for (i, node) in NODES.iter().enumerate() {
            let arr = v["n"][node.to_string()]
                .as_array()
                .ok_or("missing node history")?;
            if arr.len() != 6 {
                return Err("invalid node history width".into());
            }
            for (d, x) in arr.iter().enumerate() {
                nodes[i][d] = x.as_f64().ok_or("non-numeric node history")?;
            }
        }
        let g = v["g"].as_array().ok_or("missing global history")?;
        if g.len() != 23 {
            return Err("invalid global history width".into());
        }
        let mut globals = [0.0; 23];
        for (i, x) in g.iter().enumerate() {
            globals[i] = x.as_f64().ok_or("non-numeric global history")?;
        }
        if !time.is_finite()
            || !nodes.iter().flatten().all(|x| x.is_finite())
            || !globals.iter().all(|x| x.is_finite())
        {
            return Err("nonfinite reference sample".into());
        }
        rows.push((time, nodes, globals));
    }
    let expected = (5.0 / dt).round() as usize + 1;
    if rows.len() != expected {
        return Err(format!(
            "reference sample count {} != expected {expected}",
            rows.len()
        ));
    }
    for (k, (time, _, _)) in rows.iter().enumerate() {
        if (time - k as f64 * dt).abs() > 1e-6 {
            return Err("reference sample time drift".into());
        }
    }
    Ok(Reference { dt, rows })
}

/// Accumulates squared error/norm pairs for one relative-RMS metric.
#[derive(Default)]
struct Rms {
    error: f64,
    norm: f64,
    count: usize,
}

impl Rms {
    fn push(&mut self, native: f64, reference: f64) {
        self.error += (native - reference).powi(2);
        self.norm += reference.powi(2);
        self.count += 1;
    }
    fn relative(&self) -> f64 {
        if self.norm > 0. {
            self.error.sqrt() / self.norm.sqrt()
        } else if self.error == 0. {
            0.
        } else {
            f64::INFINITY
        }
    }
}

struct BranchMetrics {
    // Nodal fields [node][component] over the gated window.
    nodal_window: [[Rms; 6]; 3],
    nodal_max_window: f64,
    // Nodal fields over the full trajectory (informational on fine).
    nodal_full: [[Rms; 6]; 3],
    nodal_max_full: f64,
    // Energy fields at force time over the gated window / full run.
    energy_window: [Rms; 6],
    energy_full: [Rms; 6],
    end_time: f64,
    failed_elements: usize,
}

/// Runs one branch and streams the comparison against `reference`.
///
/// `window_end` bounds the discrete-parity window (5.0 on the coarse
/// branch, [`FINE_PREFIX_END`] on the fine branch); full-trajectory
/// statistics are accumulated regardless.
fn run_branch(reference: &Reference, window_end: f64) -> Result<BranchMetrics, String> {
    let dt = reference.dt;
    let steps = reference.rows.len() - 1;
    let mut simulation = tetra_material::OriginalTetraTransient::new()?;
    let initial = simulation.assembly.position.clone();
    let energy_index = [0usize, 1, 8, 12, 13, 14];
    let mut metrics = BranchMetrics {
        nodal_window: Default::default(),
        nodal_max_window: 0.0,
        nodal_full: Default::default(),
        nodal_max_full: 0.0,
        energy_window: Default::default(),
        energy_full: Default::default(),
        end_time: 0.0,
        failed_elements: 0,
    };
    // Cycle 0: initial state must match the zero sample.
    for step in 1..=steps {
        let output = simulation.step(dt)?;
        let (_, ref_nodes, _) = &reference.rows[step];
        let in_window = simulation.time <= window_end + 1e-12;
        for (i, node) in NODES.iter().enumerate() {
            let position = simulation.assembly.position[node];
            let velocity = simulation.assembly.velocity[node];
            let origin = initial[node];
            let native = [
                position[0] - origin[0],
                position[1] - origin[1],
                position[2] - origin[2],
                velocity[0],
                velocity[1],
                velocity[2],
            ];
            for d in 0..6 {
                let diff = (native[d] - ref_nodes[i][d]).abs();
                if !diff.is_finite() {
                    return Err(format!("nonfinite native node state at step {step}"));
                }
                metrics.nodal_max_full = metrics.nodal_max_full.max(diff);
                metrics.nodal_full[i][d].push(native[d], ref_nodes[i][d]);
                if in_window {
                    metrics.nodal_max_window = metrics.nodal_max_window.max(diff);
                    metrics.nodal_window[i][d].push(native[d], ref_nodes[i][d]);
                }
            }
        }
        // Energies are phased at the start-of-step force time.
        let (_, _, ref_globals) = &reference.rows[step - 1];
        let native_energy = [
            output.internal_work,
            output.force_time_kinetic,
            output.force_time_external_work,
            output.contact.forces.elastic_energy,
            output.contact_friction_work,
            output.contact_damping_work,
        ];
        for (j, value) in native_energy.iter().enumerate() {
            if !value.is_finite() {
                return Err(format!("nonfinite native energy at step {step}"));
            }
            metrics.energy_full[j].push(*value, ref_globals[energy_index[j]]);
            if output.force_time <= window_end + 1e-12 {
                metrics.energy_window[j].push(*value, ref_globals[energy_index[j]]);
            }
        }
    }
    metrics.end_time = simulation.time;
    metrics.failed_elements = simulation
        .assembly
        .states
        .iter()
        .filter(|s| s.failure.activity() == 0.)
        .count();
    Ok(metrics)
}

/// Relative RMS of coarse-vs-fine vendor trajectories on the fine grid.
fn scatter(coarse: &Reference, fine: &Reference, node: usize, component: usize) -> f64 {
    let mut error = 0.0;
    let mut norm = 0.0;
    for (time, nodes, _) in &fine.rows {
        let reference = nodes[node][component];
        let x = time / coarse.dt;
        let lo = x.floor() as usize;
        let hi = (lo + 1).min(coarse.rows.len() - 1);
        let w = x - lo as f64;
        let coarse_value =
            coarse.rows[lo].1[node][component] * (1.0 - w) + coarse.rows[hi].1[node][component] * w;
        error += (coarse_value - reference).powi(2);
        norm += reference.powi(2);
    }
    error.sqrt() / norm.sqrt()
}

fn max_relative(groups: &[[Rms; 6]; 3]) -> f64 {
    groups
        .iter()
        .flatten()
        .map(Rms::relative)
        .fold(0.0_f64, f64::max)
}

fn compare(
    coarse_reference: &Reference,
    fine_reference: &Reference,
    coarse: &BranchMetrics,
    fine: &BranchMetrics,
) -> Result<QaResult, String> {
    let mut result = QaResult::passed(ID)
        .requested_backend("cpu")
        .actual_backend("cpu")
        .reference("OpenCourant original TYPE25 tetra4 mesh, diagnostic history at /DTIX 1e-4 (coarse) and 5e-5 (fine); starter adds history output only")
        .reference_checksum(format!(
            "coarse-sha256:{};fine-sha256:{}",
            checksum(COARSE_REFERENCE),
            checksum(FINE_REFERENCE)
        ))
        .input_checksum(format!(
            "starter-sha256:{STARTER_SHA};coarse-engine-sha256:{};fine-engine-sha256:{}",
            checksum(COARSE_ENGINE.as_bytes()),
            checksum(FINE_ENGINE.as_bytes())
        ))
        .dimension("original TYPE25 tetra mesh, nodes 13/14/170 and six global energies per cycle, END=5")
        .formulation("native source-order TYPE25 tetra transient at the external branch timesteps (no interpolation): discrete parity per branch")
        .tolerance("coarse full trajectory: max nodal error <=1e-8, nodal relative RMS <=1e-9, energy relative RMS <=1e-7; fine prefix t<=1.40: max nodal <=1e-8, nodal relative RMS <=1e-9, energy relative RMS <=1e-8; vendor coarse-vs-fine scatter on node 13 DX/VX >=5% (separation evidence); fine full-trajectory agreement recorded informationally");
    result = result
        .metric("coarse_end_time", coarse.end_time)
        .minimum("coarse_end_time", 5.0 - 1e-9)
        .metric("fine_end_time", fine.end_time)
        .minimum("fine_end_time", 5.0 - 1e-9)
        .metric("coarse_max_nodal_error", coarse.nodal_max_window)
        .maximum("coarse_max_nodal_error", 1e-8)
        .metric(
            "coarse_nodal_relative_rms",
            max_relative(&coarse.nodal_window),
        )
        .maximum("coarse_nodal_relative_rms", 1e-9)
        .metric("fine_prefix_max_nodal_error", fine.nodal_max_window)
        .maximum("fine_prefix_max_nodal_error", 1e-8)
        .metric(
            "fine_prefix_nodal_relative_rms",
            max_relative(&fine.nodal_window),
        )
        .maximum("fine_prefix_nodal_relative_rms", 1e-9)
        .metric("fine_full_max_nodal_error", fine.nodal_max_full)
        .metric("coarse_failed_elements", coarse.failed_elements as f64)
        .metric("fine_failed_elements", fine.failed_elements as f64);
    const ENERGY_NAMES: [&str; 6] = [
        "internal_work",
        "kinetic",
        "external_work",
        "contact_elastic",
        "contact_friction",
        "contact_damping",
    ];
    for (j, name) in ENERGY_NAMES.iter().enumerate() {
        let key = format!("coarse_energy_relative_rms:{name}");
        result = result
            .metric(&key, coarse.energy_window[j].relative())
            .maximum(key, 1e-7);
        let key = format!("fine_prefix_energy_relative_rms:{name}");
        result = result
            .metric(&key, fine.energy_window[j].relative())
            .maximum(key, 1e-8);
        result = result.metric(
            format!("fine_full_energy_relative_rms:{name}"),
            fine.energy_full[j].relative(),
        );
    }
    for (i, node) in NODES.iter().enumerate() {
        for d in 0..6 {
            result = result.metric(
                format!("fine_full_nodal_relative_rms:{node}:{d}"),
                fine.nodal_full[i][d].relative(),
            );
        }
    }
    // Separation evidence: the vendor branches themselves disagree
    // far above parity tolerances on the driven node, so a single
    // fine-trajectory target does not exist at 1% accuracy.
    result = result
        .metric(
            "vendor_scatter_13_dx",
            scatter(coarse_reference, fine_reference, 0, 0),
        )
        .minimum("vendor_scatter_13_dx", 0.05)
        .metric(
            "vendor_scatter_13_vx",
            scatter(coarse_reference, fine_reference, 0, 3),
        )
        .minimum("vendor_scatter_13_vx", 0.05);
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let coarse_reference =
        read_reference(COARSE_REFERENCE, COARSE_ENGINE, COARSE_ENGINE_SHA, 1e-4)?;
    let fine_reference = read_reference(FINE_REFERENCE, FINE_ENGINE, FINE_ENGINE_SHA, 5e-5)?;
    let (coarse, fine) = rayon::join(
        || run_branch(&coarse_reference, 5.0),
        || run_branch(&fine_reference, FINE_PREFIX_END),
    );
    compare(&coarse_reference, &fine_reference, &coarse?, &fine?)
}

fn main() -> ExitCode {
    let result = run().unwrap_or_else(|error| QaResult::failed(ID, error));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(json) => println!("QA_RESULT: {json}"),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    println!("{}", if passed { "SUCCESS" } else { "FAILED" });
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_references_match_deck_hashes_and_grids() {
        let coarse =
            read_reference(COARSE_REFERENCE, COARSE_ENGINE, COARSE_ENGINE_SHA, 1e-4).unwrap();
        let fine = read_reference(FINE_REFERENCE, FINE_ENGINE, FINE_ENGINE_SHA, 5e-5).unwrap();
        assert_eq!(coarse.rows.len(), 50_001);
        assert_eq!(fine.rows.len(), 100_001);
        // The first sample is the undeformed state in both branches.
        assert!(coarse.rows[0].1.iter().flatten().all(|v| *v == 0.0));
        assert!(fine.rows[0].1.iter().flatten().all(|v| *v == 0.0));
        // Tampered engine deck must be rejected by hash.
        let tampered = COARSE_ENGINE.replace("/DTIX", "/DTIX ");
        assert!(read_reference(COARSE_REFERENCE, &tampered, COARSE_ENGINE_SHA, 1e-4).is_err());
    }

    #[test]
    fn rms_relative_handles_zero_reference() {
        let mut rms = Rms::default();
        rms.push(0.0, 0.0);
        assert_eq!(rms.relative(), 0.0);
        rms.push(1.0, 0.0);
        assert_eq!(rms.relative(), f64::INFINITY);
        let mut ok = Rms::default();
        ok.push(1.0000001, 1.0);
        assert!(ok.relative() < 1.1e-7 && ok.relative() > 0.9e-7);
    }

    #[test]
    fn scatter_of_identical_grid_is_zero_and_shifted_is_positive() {
        let reference = |offset: f64| Reference {
            dt: 1.0,
            rows: (0..3)
                .map(|k| {
                    (
                        k as f64,
                        [
                            [k as f64 + offset, 0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0; 6],
                            [0.0; 6],
                        ],
                        [0.0; 23],
                    )
                })
                .collect(),
        };
        assert_eq!(scatter(&reference(0.0), &reference(0.0), 0, 0), 0.0);
        assert!(scatter(&reference(0.5), &reference(0.0), 0, 0) > 0.0);
    }

    #[test]
    fn corrupted_branch_metrics_cannot_pass() {
        let coarse_reference =
            read_reference(COARSE_REFERENCE, COARSE_ENGINE, COARSE_ENGINE_SHA, 1e-4).unwrap();
        let fine_reference =
            read_reference(FINE_REFERENCE, FINE_ENGINE, FINE_ENGINE_SHA, 5e-5).unwrap();
        let empty = || BranchMetrics {
            nodal_window: Default::default(),
            nodal_max_window: 0.0,
            nodal_full: Default::default(),
            nodal_max_full: 0.0,
            energy_window: Default::default(),
            energy_full: Default::default(),
            end_time: 5.0,
            failed_elements: 0,
        };
        // Zero accumulated error with nonzero reference norm requires
        // actually matching samples: push a corrupted nodal sample.
        let mut corrupted = empty();
        corrupted.nodal_max_window = 1.0;
        corrupted.nodal_window[0][0].push(1.0, 0.0);
        let result = compare(&coarse_reference, &fine_reference, &corrupted, &empty()).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
        assert!(result.release_eligible().is_err());
    }
}
