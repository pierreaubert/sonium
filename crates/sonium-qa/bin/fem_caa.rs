//! Phase-5 lane 5D G-leg: CAA validation vs FLUIDE_NEW goldens.
//!
//! Offline replay (no engine at gate time): loads the checked-in
//! `FLUIDE_NEW/COMPA1B` and `FLUIDE_NEW/EBCS/INIV` goldens, checks
//! golden-anchored conservation rows on bare-name channels, derives
//! harmonic analogy sources from probe histories through the
//! production snapshot path, and scores radiation limit behavior
//! (far-field agreement, spreading, reciprocity, ring and revolved
//! convergence) with the golden's own relative tolerance as the
//! comparison band. Exit 0 = all probes PASS, exit 1 = any FAIL.
//!
//! Per-probe report lines read `PASS|FAIL <id> measured=<m>
//! bound=<b> <detail>`. Conservation rows band every sample with the
//! total channel's `(abs_tol, rel_tol)` under the schema comparison
//! rule; radiation rows compare dimensionless gaps against the replay
//! channel's `rel_tol`.
//!
//! Harness parameters (documented, not golden facts): the acoustic
//! medium is standard air (`rho0 = 1.2 kg/m^3`, `c0 = 340 m/s`);
//! probe series enter as raw unsteady signals whose `~k` ordinal
//! identities are never assumed (see `goldens/SCHEMA.md`); replay
//! geometry (unit cell/patches, observers at prescribed `kr`) lives
//! in the constants below. Deck time units convert to seconds for
//! the DFT; any other time unit fails closed.

// Rust guideline compliant 2026-02-21

use clap::Parser;
#[path = "../../sonium-fem/tests/aeroacoustic_radiation_replay.rs"]
mod native;
use native::{DECKS, DeckSpec, Row, channel, probe_radiation, time_scale_seconds};
use sonium_fem::physics::acoustics::aeroacoustics::replay::{grid_nonuniformity, within_band};
use sonium_qa::rad::oc_golden::{Golden, golden_path, load_golden};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "qa-fem-caa",
    about = "Replay FLUIDE_NEW goldens through CAA analogies."
)]
struct Args {
    /// Goldens root; defaults to the crate `goldens/` dir.
    #[arg(long)]
    goldens: Option<PathBuf>,
}

/// A part-to-total identity over bare-name channels.
struct Partition {
    id: &'static str,
    total: &'static str,
    parts: &'static [&'static str],
}

const COMPA1B_PARTITIONS: [Partition; 5] = [
    Partition {
        id: "mass-partition",
        total: "MASS",
        parts: &["Fin MASS", "Frontiere MASS", "Grossier MASS"],
    },
    Partition {
        id: "ymom-partition",
        total: "Y-MOMENTUM",
        parts: &["Fin YMOM", "Frontiere YMOM", "Grossier YMOM"],
    },
    Partition {
        id: "ie-partition",
        total: "INTERNAL ENERGY",
        parts: &["Fin IE", "Frontiere IE", "Grossier IE"],
    },
    Partition {
        id: "ke-partition",
        total: "KINETIC ENERGY",
        parts: &["Fin KE", "Frontiere KE", "Grossier KE"],
    },
    Partition {
        id: "total-energy-partition",
        total: "NO NAME",
        parts: &["INTERNAL ENERGY", "KINETIC ENERGY"],
    },
];

fn probe_provenance(golden: &Golden, tag: &str) -> Row {
    Row::new(
        format!("{tag}.normal-termination"),
        golden.meta.normal_termination,
        golden.meta.normal_termination.to_string(),
        "true".to_string(),
        format!("engine {}", golden.meta.engine),
    )
}

fn probe_grid(golden: &Golden, tag: &str) -> Row {
    let id = format!("{tag}.grid-uniformity");
    let step_channel = match channel(golden, "TIME STEP") {
        Ok(found) => found,
        Err(detail) => return Row::fail(id, detail),
    };
    match grid_nonuniformity(&golden.time) {
        Ok(spread) => Row::new(
            id,
            spread <= step_channel.rel_tol,
            format!("{spread:.3e}"),
            format!("{:.3e}", step_channel.rel_tol),
            format!("{} stamps banded by TIME STEP rel_tol", golden.time.len()),
        ),
        Err(error) => Row::fail(id, error.to_string()),
    }
}

fn probe_partition(golden: &Golden, tag: &str, partition: &Partition) -> Row {
    let id = format!("{tag}.{}", partition.id);
    let total = match channel(golden, partition.total) {
        Ok(found) => found,
        Err(detail) => return Row::fail(id, detail),
    };
    let mut parts = Vec::with_capacity(partition.parts.len());
    for name in partition.parts {
        match channel(golden, name) {
            Ok(found) => parts.push(found),
            Err(detail) => return Row::fail(id, detail),
        }
    }
    let mut worst = 0.0f64;
    let mut worst_index = 0;
    let mut failures = 0;
    for (index, expected) in total.values.iter().enumerate() {
        let actual: f64 = parts.iter().map(|part| part.values[index]).sum();
        if !within_band(actual, *expected, total.abs_tol, total.rel_tol) {
            failures += 1;
        }
        let ratio = (actual - expected).abs() / (total.abs_tol + total.rel_tol * expected.abs());
        if ratio > worst {
            worst = ratio;
            worst_index = index;
        }
    }
    Row::new(
        id,
        failures == 0,
        format!("{worst:.3e}@{worst_index}"),
        "1.000e0".to_string(),
        format!(
            "{} samples, {failures} band failures vs {}",
            total.values.len(),
            partition.total
        ),
    )
}

fn probe_iniv_mass(golden: &Golden) -> Row {
    let id = "iniv.mass-conservation".to_string();
    let fetch = |name: &str| channel(golden, name).cloned();
    let (mass, inlet, outlet) = match (fetch("MASS"), fetch("INLET MASS"), fetch("OUTLET MASS")) {
        (Ok(mass), Ok(inlet), Ok(outlet)) => (mass, inlet, outlet),
        _ => return Row::fail(id, "missing MASS/INLET MASS/OUTLET MASS".to_string()),
    };
    let mut worst = 0.0f64;
    let mut worst_index = 0;
    let mut failures = 0;
    for index in 0..mass.values.len() {
        let expected = mass.values[index];
        let actual = mass.values[0] + inlet.values[index] + outlet.values[index];
        if !within_band(actual, expected, mass.abs_tol, mass.rel_tol) {
            failures += 1;
        }
        let ratio = (actual - expected).abs() / (mass.abs_tol + mass.rel_tol * expected.abs());
        if ratio > worst {
            worst = ratio;
            worst_index = index;
        }
    }
    Row::new(
        id,
        failures == 0,
        format!("{worst:.3e}@{worst_index}"),
        "1.000e0".to_string(),
        format!("{} samples vs MASS band", mass.values.len()),
    )
}

/// Strongest fluctuation component of a detrended velocity triple.
fn replay_deck(root: &std::path::Path, spec: &DeckSpec) -> Vec<Row> {
    let mut rows = Vec::new();
    let path = golden_path(root, spec.deck);
    let golden = match load_golden(&path) {
        Ok(loaded) => loaded,
        Err(error) => {
            return vec![Row::fail(
                format!("{}.load", spec.tag),
                format!("{}: {error}", path.display()),
            )];
        }
    };
    rows.push(probe_provenance(&golden, spec.tag));
    rows.push(probe_grid(&golden, spec.tag));
    if spec.tag == "compa1b" {
        for partition in &COMPA1B_PARTITIONS {
            rows.push(probe_partition(&golden, spec.tag, partition));
        }
    } else {
        rows.push(probe_iniv_mass(&golden));
    }
    let time_scale = match time_scale_seconds(&golden.meta.deck_units) {
        Ok(scale) => scale,
        Err(detail) => {
            rows.push(Row::fail(format!("{}.replay-tone", spec.tag), detail));
            return rows;
        }
    };
    let band = match channel(&golden, spec.pressure_channel) {
        Ok(found) => found.rel_tol,
        Err(detail) => {
            rows.push(Row::fail(format!("{}.replay-tone", spec.tag), detail));
            return rows;
        }
    };
    rows.extend(probe_radiation(&golden, spec, time_scale, band));
    rows
}

fn main() {
    let args = Args::parse();
    let root = args
        .goldens
        .clone()
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("goldens"));
    let mut rows = Vec::new();
    for spec in &DECKS {
        rows.extend(replay_deck(&root, spec));
    }
    let mut failures = 0;
    for row in &rows {
        if row.passed {
            println!(
                "PASS {:<34} measured={:<14} bound={:<10} {}",
                row.id, row.measured, row.bound, row.detail
            );
        } else {
            failures += 1;
            println!(
                "FAIL {:<34} measured={:<14} bound={:<10} {}",
                row.id, row.measured, row.bound, row.detail
            );
        }
    }
    println!(
        "qa-fem-caa: {}/{} probes PASS",
        rows.len() - failures,
        rows.len()
    );
    if failures > 0 {
        println!("FAILED: qa-fem-caa");
        std::process::exit(1);
    }
    println!("SUCCESS: qa-fem-caa");
}
