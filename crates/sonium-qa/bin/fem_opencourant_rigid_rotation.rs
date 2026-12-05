//! Discrete-branch parity gate for the original ROTA ordered constraints.
//!
//! The fixture applies incompatible translation and rigid-rotation
//! constraints in a fixed vendor order, so its trajectory is a
//! timestep-dependent discrete mechanism rather than convergent
//! physical motion: at the original step the vendor selects its
//! finite-chord branch (final radius about 0.9802, initial slave
//! acceleration 4000), and at the halved step its cross-product branch
//! (radius 1.0, acceleration 8000). This gate certifies that the
//! native ordered-constraint integration reproduces each vendor branch
//! against the matching independently executed reference, and that the
//! branches remain mutually distinguishable. No continuum convergence
//! is claimed for this fixture.

// Rust guideline compliant 2026-02-21
#[path = "support/rigid_rotation.rs"]
mod native;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::process::ExitCode;

const ID: &str = "fem.opencourant.rigid-rotation.native-parity.v1";
const CASE: &str = "KIN_CONSTRAINTS/RBODY/ROTA";
const STARTER_SHA: &str = "566c17427fafd1432fcbc7926faf3d96a5a57f00c4c151176c65d379a261911d";
const ENGINE_SHA: &str = "6d49836a587fde5e46f520b860b3982261c1ea8de213fa7509a978efc73facfc";
const REFINED_ENGINE_SHA: &str = "9a393d455ee0bb88ca0aab27c817678550e2fb9ae45f5d9df6099a1a90d23c65";
const ORIGINAL: &str = include_str!("../goldens/miniqa/KIN_CONSTRAINTS/RBODY/ROTA.json");
const REFINED: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/KIN_CONSTRAINTS/RBODY/ROTA/reference.json"
);
const ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/KIN_CONSTRAINTS/RBODY/ROTA/original_engine.rad"
);
const REFINED_ENGINE: &str = include_str!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/KIN_CONSTRAINTS/RBODY/ROTA/reference_engine.rad"
);
const STARTER: &[u8] = include_bytes!(
    "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/KIN_CONSTRAINTS/RBODY/ROTA/original_starter.rad"
);

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_reference(source: &str, engine: &str, engine_sha: &str) -> Result<Golden, String> {
    if checksum(STARTER) != STARTER_SHA || checksum(ENGINE.as_bytes()) != ENGINE_SHA {
        return Err("original physical deck identity mismatch".into());
    }
    // The only permitted refinement change is the /DTIX integration cap.
    let expected = ENGINE.replace("0.001 0.001", "0.0005 0.0005");
    if engine_sha == ENGINE_SHA && engine != ENGINE {
        return Err("original engine deck mismatch".into());
    }
    if engine_sha == REFINED_ENGINE_SHA && engine != expected {
        return Err("refinement changed physical input cards".into());
    }
    if checksum(engine.as_bytes()) != engine_sha {
        return Err("engine deck hash mismatch".into());
    }
    let g: Golden = serde_json::from_str(source).map_err(|e| e.to_string())?;
    if g.schema != "opencourant-golden-v1"
        || g.case != CASE
        || !g.meta.normal_termination
        || g.meta.deck_sha256.starter != STARTER_SHA
        || g.meta.deck_sha256.engine.as_deref() != Some(engine_sha)
        || g.channels.len() != 50
    {
        return Err("reference identity, termination, hashes or history coverage mismatch".into());
    }
    if g.time.len() < 1000
        || g.time[0] != 0.
        || *g.time.last().unwrap() < native::END - 0.02
        || !g.time.windows(2).all(|p| p[1] > p[0] && p[1].is_finite())
    {
        return Err("incomplete or invalid reference time grid".into());
    }
    for (name, channel) in &g.channels {
        if channel.values.len() != g.time.len() || !channel.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid reference channel {name}"));
        }
    }
    Ok(g)
}

/// Native channel value at time `t`, linearly interpolated on the
/// uniform integration grid. Matched reference samples land exactly
/// on grid points; the refined engine output sits on the halved grid,
/// which the coarse cross-branch comparison reaches by interpolation.
fn native_at(run: &[native::State], h: f64, t: f64, name: &str) -> Result<f64, String> {
    if !t.is_finite() || t < 0. || t > native::END {
        return Err("reference time outside simulation".into());
    }
    let position = t / h;
    let lo = (position.floor() as usize).min(run.len() - 1);
    let hi = (lo + 1).min(run.len() - 1);
    let value = |state: &native::State| {
        state
            .channel(name)
            .ok_or_else(|| format!("unmapped history: {name}"))
    };
    let (a, b) = (value(&run[lo])?, value(&run[hi])?);
    let w = position - lo as f64;
    Ok(a + w * (b - a))
}

/// Duration-weighted RMS budget of one native run against one golden.
fn channel_budget(
    run: &[native::State],
    h: f64,
    golden: &Golden,
    name: &str,
) -> Result<f64, String> {
    let channel = &golden.channels[name];
    let mut error = 0.;
    let mut norm = 0.;
    for (i, &t) in golden.time.iter().enumerate() {
        let predicted = native_at(run, h, t, name)?;
        let weight = 0.5
            * (golden.time.get(i + 1).copied().unwrap_or(t)
                - if i == 0 { t } else { golden.time[i - 1] });
        error += weight * (predicted - channel.values[i]).powi(2);
        norm += weight * channel.values[i].powi(2);
    }
    Ok(error.sqrt() / (0.01 * norm.sqrt() + 1e-8 * native::END.sqrt()))
}

fn compare(
    original: &Golden,
    refined: &Golden,
    coarse: &[native::State],
    fine: &[native::State],
) -> Result<QaResult, String> {
    if original.channels.keys().ne(refined.channels.keys()) {
        return Err("reference channel coverage mismatch".into());
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original OpenCourant KIN_CONSTRAINTS/RBODY/ROTA golden and one independently executed /DTIX halving")
        .reference_checksum(format!("original-sha256:{};refined-sha256:{}", checksum(ORIGINAL.as_bytes()), checksum(REFINED.as_bytes())))
        .input_checksum(format!("starter-sha256:{STARTER_SHA};original-engine-sha256:{ENGINE_SHA};refined-engine-sha256:{REFINED_ENGINE_SHA}"))
        .dimension("two nodes, planar slave state, imposed 2 rad/s rigid rotation with fixed translations; full 10 seconds")
        .formulation("native ordered translation/rigid constraint update with vendor finite-chord and cross-product branches, central-difference rotational correction and unfiltered accelerometer export")
        .tolerance("all 49 physical histories <=1% weighted RMS plus 1e-8 absolute floor at each step against its matching reference; cross-branch acceleration budgets >1 and final-radius separation >0.01 (branches distinguishable); discrete-branch parity only, no continuum convergence claim");
    for (branch, run, h, golden) in [
        ("coarse", coarse, 0.001, original),
        ("fine", fine, 0.0005, refined),
    ] {
        for name in golden.channels.keys().filter(|n| n.as_str() != "TIME STEP") {
            let key = format!("history_budget:{branch}:{name}");
            result = result
                .metric(&key, channel_budget(run, h, golden, name)?)
                .maximum(&key, 1.);
        }
        let radius = run.last().ok_or("empty native trajectory")?.radius();
        result = result.metric(format!("final_radius:{branch}"), radius);
    }
    // The two vendor branches are different discrete trajectories: the
    // coarse native run must visibly disagree with the fine reference
    // (and conversely) on the impulse channel that carries the
    // mechanism, and the final radii must stay separated (finite-chord
    // branch about 0.9802, cross-product branch 1.0). Slave
    // displacements alone do not discriminate the branches over full
    // rotations, so they are not used for this check.
    for (key, value) in [
        (
            "cross_branch_coarse_vs_fine:NULL 2 accelnod2 ~2",
            channel_budget(coarse, 0.001, refined, "NULL 2 accelnod2 ~2")?,
        ),
        (
            "cross_branch_fine_vs_coarse:NULL 2 accelnod2 ~2",
            channel_budget(fine, 0.0005, original, "NULL 2 accelnod2 ~2")?,
        ),
    ] {
        result = result.metric(key, value).minimum(key, 1.);
    }
    let separation = (coarse.last().ok_or("empty native trajectory")?.radius()
        - fine.last().ok_or("empty native trajectory")?.radius())
    .abs();
    result = result
        .metric("branch_radius_separation", separation)
        .minimum("branch_radius_separation", 0.01);
    if let Err(error) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(error);
    }
    Ok(result)
}

fn run() -> Result<QaResult, String> {
    let original = read_reference(ORIGINAL, ENGINE, ENGINE_SHA)?;
    let refined = read_reference(REFINED, REFINED_ENGINE, REFINED_ENGINE_SHA)?;
    let coarse = native::solve(0.001)?;
    let fine = native::solve(0.0005)?;
    compare(&original, &refined, &coarse, &fine)
}

fn main() -> ExitCode {
    let result = run().unwrap_or_else(|e| QaResult::failed(ID, e));
    let passed = result.status == QaStatus::Passed;
    match result.to_json_line() {
        Ok(line) => println!("QA_RESULT: {line}"),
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

    fn references() -> (Golden, Golden) {
        (
            read_reference(ORIGINAL, ENGINE, ENGINE_SHA).unwrap(),
            read_reference(REFINED, REFINED_ENGINE, REFINED_ENGINE_SHA).unwrap(),
        )
    }

    #[test]
    fn reference_identity_and_engine_edits_are_checked() {
        let (original, refined) = references();
        assert_eq!(original.channels.len(), 50);
        assert_eq!(refined.channels.len(), 50);
        assert!(read_reference(REFINED, ENGINE, REFINED_ENGINE_SHA).is_err());
        assert!(read_reference(ORIGINAL, REFINED_ENGINE, ENGINE_SHA).is_err());
        assert!(
            read_reference(
                REFINED,
                &REFINED_ENGINE.replace("10\n", "9\n"),
                REFINED_ENGINE_SHA
            )
            .is_err()
        );
    }

    #[test]
    fn swapped_branch_runs_cannot_pass() {
        let (original, refined) = references();
        let coarse = native::solve(0.001).unwrap();
        let fine = native::solve(0.0005).unwrap();
        // Each run replayed against the other branch's reference slot:
        // the gate compares coarse against the original golden, so
        // feeding the fine run there must fail the release thresholds.
        let result = compare(&original, &refined, &fine, &coarse).unwrap();
        assert_eq!(result.status, QaStatus::Failed);
    }

    #[test]
    fn corrupted_slave_acceleration_cannot_pass() {
        let (original, refined) = references();
        let coarse = native::solve(0.001).unwrap();
        let mut fine = native::solve(0.0005).unwrap();
        for state in &mut fine {
            state.acceleration[1] *= 0.5;
        }
        let result = compare(&original, &refined, &coarse, &fine).unwrap();
        assert!(result.metrics["history_budget:fine:NULL 2 accelnod2 ~2"] > 1.);
        assert_eq!(result.status, QaStatus::Failed);
    }
}
