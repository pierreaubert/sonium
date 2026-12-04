//! Full-history, fail-closed gate for the original Python-driven tube.

// Rust guideline compliant 2026-02-21
use super::{
    END, Model,
    dynamics::{self, Run},
    observation,
};
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus, rad::oc_golden::Golden};
use std::io::Read;
const ID: &str = "fem.opencourant.python-tube.native-parity.v1";
fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn artifacts() -> [(&'static [u8], &'static str, f64); 2] {
    [
        (
            include_bytes!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/ultrafine_fine_reference.json.gz"
            ),
            include_str!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/ultrafine_fine_engine.rad"
            ),
            5e-10,
        ),
        (
            include_bytes!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/energy_refined_fine_reference.json.gz"
            ),
            include_str!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/energy_refined_fine_engine.rad"
            ),
            2.5e-10,
        ),
    ]
}
fn references() -> Result<[Golden; 2], String> {
    let mut result = Vec::new();
    for (bytes, engine, dt) in artifacts() {
        let expected = format!(
            "{}/DTIX\n{dt:0.15}    {dt:0.15}\n",
            super::ENGINE.replace("1E-04", "1E-05")
        );
        if engine != expected {
            return Err("reference changed original physical cards".into());
        }
        let mut source = String::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_string(&mut source)
            .map_err(|e| e.to_string())?;
        let g: Golden = serde_json::from_str(&source).map_err(|e| e.to_string())?;
        if g.schema != "opencourant-golden-v1"
            || g.case != "PYTHON/FUNCT_PYTHON"
            || !g.meta.normal_termination
            || g.channels.len() != 53
            || g.meta.deck_sha256.starter != checksum(super::STARTER.as_bytes())
            || g.meta.deck_sha256.engine.as_deref() != Some(checksum(engine.as_bytes()).as_str())
        {
            return Err("reference identity, termination or coverage mismatch".into());
        }
        validate_grid(&g.time, 0.00149 - 1e-12)?;
        for (name, channel) in &g.channels {
            if channel.values.len() != g.time.len() || channel.values.iter().any(|v| !v.is_finite())
            {
                return Err(format!("invalid reference channel {name}"));
            }
        }
        result.push(g);
    }
    let refs: [Golden; 2] = result.try_into().map_err(|_| "missing reference")?;
    if refs[0].channels.keys().ne(refs[1].channels.keys()) {
        return Err("reference channel mismatch".into());
    }
    Ok(refs)
}
fn validate_grid(time: &[f64], minimum_end: f64) -> Result<(), String> {
    if time.len() < 2
        || time[0] != 0.
        || time[time.len() - 1] < minimum_end
        || !time
            .iter()
            .all(|t| t.is_finite() && (0. ..=END + 1e-12).contains(t))
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("incomplete or invalid history time grid".into());
    }
    Ok(())
}

fn interpolate(time: &[f64], values: &[f64], t: f64) -> Result<f64, String> {
    if time.len() < 2
        || time.len() != values.len()
        || !t.is_finite()
        || t < time[0]
        || t > time[time.len() - 1]
    {
        return Err("observation outside history or invalid history length".into());
    }
    let hi = time.partition_point(|s| *s < t).min(time.len() - 1);
    let lo = hi.saturating_sub(1);
    let w = if hi == lo {
        0.
    } else {
        (t - time[lo]) / (time[hi] - time[lo])
    };
    let value = (1. - w) * values[lo] + w * values[hi];
    if !value.is_finite() {
        return Err("nonfinite history observation".into());
    }
    Ok(value)
}

#[cfg(test)]
fn budget(time: &[f64], actual: &[f64], reference: &[f64], relative: f64) -> Result<f64, String> {
    budget_scaled(time, actual, reference, reference, relative)
}

/// Weighted RMS budget whose normalization norm is taken from `scale`.
///
/// The NO NAME channel is each integrator's own energy-balance error,
/// which converges to zero under refinement; a relative norm on the
/// channel itself is then scale-invariant and can never certify
/// agreement. Following the verified spring-hardening gates, NO NAME
/// is normalized by the EXTERNAL WORK history instead: independent
/// integrators need not reproduce each other's numerical error, only
/// keep it small against the total work. NO NAME consistency with the
/// printed energy terms is checked separately by the reference energy
/// identity, and the native balance by `native_work_error`.
fn budget_scaled(
    time: &[f64],
    actual: &[f64],
    reference: &[f64],
    scale: &[f64],
    relative: f64,
) -> Result<f64, String> {
    if time.len() < 2
        || actual.len() != time.len()
        || reference.len() != time.len()
        || scale.len() != time.len()
        || !actual
            .iter()
            .chain(reference)
            .chain(scale)
            .all(|x| x.is_finite())
        || !time.iter().all(|x| x.is_finite())
        || !time.windows(2).all(|p| p[1] > p[0])
    {
        return Err("invalid histories for comparison".into());
    }
    let mut error = 0.;
    let mut norm = 0.;
    for i in 1..time.len() {
        let w = 0.5 * (time[i] - time[i - 1]);
        error +=
            w * ((actual[i] - reference[i]).powi(2) + (actual[i - 1] - reference[i - 1]).powi(2));
        norm += w * (scale[i].powi(2) + scale[i - 1].powi(2));
    }
    let value =
        error.sqrt() / (relative * norm.sqrt() + 1e-8 * (time[time.len() - 1] - time[0]).sqrt());
    if !value.is_finite() {
        return Err("nonfinite history budget".into());
    }
    Ok(value)
}

// Preserve all interpolation knots from both trajectories on their common domain.
fn history_budget(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], rel: f64) -> Result<f64, String> {
    history_budget_scaled(ta, a, tb, b, tb, b, rel)
}

/// [`history_budget`] with the normalization norm taken from `(ts, s)`.
fn history_budget_scaled(
    ta: &[f64],
    a: &[f64],
    tb: &[f64],
    b: &[f64],
    ts: &[f64],
    s: &[f64],
    rel: f64,
) -> Result<f64, String> {
    if ta.len() < 2 || tb.len() < 2 || ts.len() < 2 {
        return Err("missing history grid".into());
    }
    let end = ta[ta.len() - 1].min(tb[tb.len() - 1]).min(ts[ts.len() - 1]);
    let mut grid: Vec<_> = ta
        .iter()
        .chain(tb)
        .chain(ts)
        .copied()
        .filter(|t| *t <= end)
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let a = grid
        .iter()
        .map(|t| interpolate(ta, a, *t))
        .collect::<Result<Vec<_>, _>>()?;
    let b = grid
        .iter()
        .map(|t| interpolate(tb, b, *t))
        .collect::<Result<Vec<_>, _>>()?;
    let s = grid
        .iter()
        .map(|t| interpolate(ts, s, *t))
        .collect::<Result<Vec<_>, _>>()?;
    budget_scaled(&grid, &a, &b, &s, rel)
}

fn validate_native(model: &Model, run: &Run, reference: &Golden) -> Result<(), String> {
    dynamics::validate_final_state(model, run)?;
    if run.end != END
        || run.shells != 1000
        || run.free_spatial_dofs != 5700
        || !run.dt.is_finite()
        || run.dt <= 0.
        || (run.dt * run.steps as f64 - END).abs() > 1e-12 * END
        || run.history.len() != run.physical_history.len()
    {
        return Err("incomplete native original spatial/time scope".into());
    }
    let time: Vec<_> = run.history.iter().map(|s| s.time).collect();
    validate_grid(&time, END)?;
    for (state, channels) in run.history.iter().zip(&run.physical_history) {
        if channels.keys().map(String::as_str).ne(reference
            .channels
            .keys()
            .map(String::as_str)
            .filter(|n| *n != "TIME STEP"))
            || channels != &observation::channels(state)
            || channels.values().any(|x| !x.is_finite())
            || !state.energy_residual.is_finite()
            || !state.damping.is_finite()
            || !state.mass_injection_energy.is_finite()
            || state.deleted_shells != 0
        {
            return Err("missing/nonfinite native channel or unexpected shell deletion".into());
        }
    }
    Ok(())
}
/// Compares all 52 physical histories and rejects incomplete native evolution.
///
/// # Errors
/// Rejects invalid reference identity, incomplete native state or invalid histories.
pub fn compare(model: &Model, native: &[Run; 2]) -> Result<QaResult, String> {
    let refs = references()?;
    for s in native {
        validate_native(model, s, &refs[0])?;
    }
    if (native[0].dt - 2. * native[1].dt).abs() > 1e-12 * native[0].dt {
        return Err("native runs are not an independent half-step pair".into());
    }
    let mut result = QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .reference("original Python-driven OpenCourant tube, independent fixed-step reference pair")
        .input_checksum(format!("starter:{};engine:{}",checksum(super::STARTER.as_bytes()),checksum(super::ENGINE.as_bytes())))
        .reference_checksum(artifacts().iter().map(|(b,_,_)|checksum(b)).collect::<Vec<_>>().join(";"))
        .dimension("1052 nodes, 1000 QEPH shells, 5000 material points, 5700 free spatial DOFs; END=0.0015")
        .formulation("finite shell kinematics, original LAW2/ORTHSTRAIN, rigid rings and Python motion, 5 percent targeted mass control")
        .tolerance("52 physical histories: 1% RMS + 1e-8 absolute; NO NAME (energy-balance error) normalized by EXTERNAL WORK as in the verified spring-hardening gates, with its consistency gated by the reference energy identity and native work error; native temporal 0.1%; external temporal 1%; work 1e-4; reference energy identity 2e-6");
    let times = native
        .each_ref()
        .map(|s| s.history.iter().map(|p| p.time).collect::<Vec<_>>());
    for (i, s) in native.iter().enumerate() {
        let scale = s
            .history
            .iter()
            .map(|p| p.external_work.abs())
            .fold(0_f64, f64::max);
        if scale <= 0. {
            return Err("native imposed work was not executed".into());
        }
        let error = s
            .history
            .iter()
            .map(|p| p.energy_residual.abs() / scale)
            .fold(0_f64, f64::max);
        let key = format!("native_work_error:{i}");
        result = result.metric(&key, error).maximum(key, 1e-4);
    }
    for name in refs[0]
        .channels
        .keys()
        .filter(|n| n.as_str() != "TIME STEP")
    {
        let values = native.each_ref().map(|s| {
            s.physical_history
                .iter()
                .map(|p| p[name])
                .collect::<Vec<_>>()
        });
        // NO NAME budgets normalize by EXTERNAL WORK (see `budget_scaled`).
        let scaled = name == "NO NAME";
        let native_temporal = if scaled {
            let scale: Vec<_> = native[1]
                .physical_history
                .iter()
                .map(|p| p["EXTERNAL WORK"])
                .collect();
            history_budget_scaled(
                &times[0], &values[0], &times[1], &values[1], &times[1], &scale, 0.001,
            )?
        } else {
            history_budget(&times[0], &values[0], &times[1], &values[1], 0.001)?
        };
        let key = format!("native_temporal:{name}");
        result = result.metric(&key, native_temporal).maximum(key, 1.);
        let reference_temporal = if scaled {
            history_budget_scaled(
                &refs[0].time,
                &refs[0].channels[name].values,
                &refs[1].time,
                &refs[1].channels[name].values,
                &refs[1].time,
                &refs[1].channels["EXTERNAL WORK"].values,
                0.01,
            )?
        } else {
            history_budget(
                &refs[0].time,
                &refs[0].channels[name].values,
                &refs[1].time,
                &refs[1].channels[name].values,
                0.01,
            )?
        };
        let key = format!("reference_temporal:{name}");
        result = result.metric(&key, reference_temporal).maximum(key, 1.);
        for (n, v) in values.iter().enumerate() {
            for (r, g) in refs.iter().enumerate() {
                let value = if scaled {
                    history_budget_scaled(
                        &times[n],
                        v,
                        &g.time,
                        &g.channels[name].values,
                        &g.time,
                        &g.channels["EXTERNAL WORK"].values,
                        0.01,
                    )?
                } else {
                    history_budget(&times[n], v, &g.time, &g.channels[name].values, 0.01)?
                };
                let key = format!("history_budget:{r}:{n}:{name}");
                result = result.metric(&key, value).maximum(key, 1.);
            }
        }
    }
    for (i, g) in refs.iter().enumerate() {
        let scale = g.channels["EXTERNAL WORK"]
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0_f64, f64::max);
        if scale <= 0. {
            return Err("reference imposed work missing".into());
        }
        let mut error = 0_f64;
        for n in 0..g.time.len() {
            let get = |key: &str| g.channels[key].values[n];
            let residual = get("KINETIC ENERGY")
                + get("ROTATION ENERGY")
                + get("INTERNAL ENERGY")
                + get("HOURGLASS ENERGY")
                + get("CONTACT ENERGY")
                - get("EXTERNAL WORK")
                - get("NO NAME");
            error = error.max(residual.abs() / scale);
        }
        let key = format!("reference_energy_identity:{i}");
        result = result.metric(&key, error).maximum(key, 2e-6);
    }
    if let Err(e) = result.release_eligible() {
        result.status = QaStatus::Failed;
        result.message = Some(e);
    }
    Ok(result)
}
/// Executes both complete original-mesh native trajectories and the parity gate.
///
/// # Errors
/// Propagates invalid dynamics, reference or comparison errors.
pub fn run() -> Result<QaResult, String> {
    let model = Model::original()?;
    let coarse = dynamics::run(&model, 2e-8, END)?;
    let fine = dynamics::run(&model, 1e-8, END)?;
    compare(&model, &[coarse, fine])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_identity_and_original_physical_cards_are_pinned() {
        assert_eq!(references().unwrap()[0].channels.len(), 53);
    }
    #[test]
    fn truncated_native_trajectory_cannot_pass_on_external_health() {
        let model = Model::original().unwrap();
        let run = dynamics::run(&model, 1e-7, 1e-7).unwrap();
        assert!(validate_native(&model, &run, &references().unwrap()[0]).is_err());
    }
    #[test]
    fn scaled_history_budget_normalizes_by_the_scale_channel() {
        let ta = [0., 0.5, 1.];
        let tb = [0., 1.];
        let tiny = [0.001, 0.001, 0.001];
        let scale = [100., 100.];
        // Error 1e-3 against a work scale of 100 at 1%: budget about 1e-3.
        let value = history_budget_scaled(&ta, &tiny, &tb, &[0., 0.], &tb, &scale, 0.01).unwrap();
        assert!((value - 1e-3).abs() < 1e-5, "{value}");
        // The unscaled relative budget on a zero reference stays huge.
        assert!(history_budget(&ta, &tiny, &tb, &[0., 0.], 0.01).unwrap() > 1e3);
        // A balance error comparable to the total work cannot pass.
        let big = [50., 50., 50.];
        assert!(history_budget_scaled(&ta, &big, &tb, &[0., 0.], &tb, &scale, 0.01).unwrap() > 1.);
        assert!(history_budget_scaled(&ta, &tiny, &tb, &[0., 0.], &[0.], &[1.], 0.01).is_err());
    }

    #[test]
    fn missing_nonfinite_and_unsampled_excursions_are_rejected() {
        assert!(history_budget(&[], &[], &[0., END], &[0., 0.], 0.01).is_err());
        assert!(budget(&[0., END], &[0., f64::NAN], &[0., 0.], 0.01).is_err());
        assert!(
            history_budget(
                &[0., END / 2., END],
                &[0., 1., 0.],
                &[0., END],
                &[0., 0.],
                0.01
            )
            .unwrap()
                > 1.
        );
    }
}
